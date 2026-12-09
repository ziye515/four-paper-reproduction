"""Build a btreplay binary that reports time through AIO completion."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def fix_reclaim_shutdown(source):
    body_start = source.index("static int reap_wait_aios(")
    body_end = source.index("\n}", body_start) + 2
    body = source[body_start:body_end]
    old_predicate = "while (tip->naios_out == 0) {"
    new_predicate = "while (tip->naios_out == 0 && !is_reap_done(tip)) {"
    old_entry = "\tif (!is_reap_done(tip)) {\n\t\tpthread_mutex_lock(&tip->mutex);\n"
    old_exit = ("\t\tnaios = tip->naios_out;\n\t\tpthread_mutex_unlock(&tip->mutex);\n"
                "\t}\n\tassert(is_reap_done(tip) || naios > 0);\n\n"
                "\treturn is_reap_done(tip) ? 0 : naios;")
    if not all(body.count(fragment) == 1 for fragment in (old_predicate, old_entry, old_exit)):
        raise ValueError("unexpected upstream AIO reclaimer")
    wait_body = body.split(old_entry, 1)[1].split(old_exit, 1)[0]
    wait_body = "\n".join(line.removeprefix("\t") for line in wait_body.splitlines()) + "\n"
    body = (body.split(old_entry, 1)[0] + "\tpthread_mutex_lock(&tip->mutex);\n"
            + wait_body.replace(old_predicate, new_predicate)
            + "\tnaios = is_reap_done(tip) ? 0 : tip->naios_out;\n"
            + "\tpthread_mutex_unlock(&tip->mutex);\n\treturn naios;\n}")
    source = source[:body_start] + body + source[body_end:]
    finished = "\ttip->send_done = 1;\n\tset_replay_done();"
    if source.count(finished) != 1:
        raise ValueError("unexpected upstream AIO sender shutdown")
    return source.replace(finished, "\tpthread_mutex_lock(&tip->mutex);\n"
                          "\ttip->send_done = 1;\n\tpthread_cond_signal(&tip->cond);\n"
                          "\tpthread_mutex_unlock(&tip->mutex);\n\tset_replay_done();")


def add_completion_histogram(source):
    start = "\t\t\tndone = io_submit(tip->ctx, ntodo, list);"
    end = "\t\tlist_move_tail(&iocbp->head, &tip->free_iocbs);"
    main = "\trem_input_files();\n\trelease_map_devs();"
    for marker in (start, end, main):
        if source.count(marker) != 1:
            raise ValueError("unexpected upstream latency instrumentation site")
    source = source.replace("\tFILE *vfp;", "\tFILE *vfp;\n\t__u64 latency_bins[4];", 1)
    source = source.replace("\tint nbytes;\n};", "\tint nbytes;\n\t__u64 submitted_at;\n};", 1)
    source = source.replace("\ttip->ofd = -1;", "\tmemset(tip->latency_bins, 0, sizeof(tip->latency_bins));\n\ttip->ofd = -1;", 1)
    source = source.replace(start, """			__u64 submitted_at = gettime();
			for (int index = 0; index < ntodo; index++) {
				struct iocb_pkt *packet = list[index]->data;
				packet->submitted_at = submitted_at;
			}
""" + start)
    completion = "\tassert(0 < ndone && ndone <= naios_out);"
    if source.count(completion) != 1:
        raise ValueError("unexpected upstream io_getevents routine")
    source = source.replace(completion, completion + "\n\t__u64 completed_at = gettime();")
    source = source.replace(end, """		__u64 latency = completed_at - iocbp->submitted_at;
		int bin = latency <= 10000 ? 0 : latency <= 20000 ? 1 : latency <= 30000 ? 2 : 3;
		tip->latency_bins[bin]++;
""" + end)
    return source.replace(main, """	unsigned long long latency_bins[4] = {0, 0, 0, 0};
	__list_for_each(p, &input_files) {
		struct thr_info *tip = list_entry(p, struct thr_info, head);
		for (int bin = 0; bin < 4; bin++)
			latency_bins[bin] += tip->latency_bins[bin];
	}
	fprintf(stderr, "\\nMEASURED_BTREPLAY_LATENCY_BINS %llu %llu %llu %llu\\n",
		latency_bins[0], latency_bins[1], latency_bins[2], latency_bins[3]);
""" + main)


def build(upstream, output, reclaim_shutdown_fix=False, completion_histogram=False):
    source = upstream / "btreplay/btreplay.c"
    original = source.read_text()
    marker = "\twait_replays_done();\n\twait_reclaims_done();\n"
    if original.count(marker) != 1:
        raise ValueError("unexpected upstream completion routine")
    measured = original.replace(
        marker,
        "\twait_replays_done();\n"
        "\t__u64 submission_end = gettime();\n"
        "\twait_reclaims_done();\n"
        '\tfprintf(stderr, "\\nMEASURED_BTREPLAY_NS %llu %llu\\n",\n'
        "\t\t(unsigned long long)(submission_end - rgenesis),\n"
        "\t\t(unsigned long long)(gettime() - rgenesis));\n",
    )
    if reclaim_shutdown_fix:
        measured = fix_reclaim_shutdown(measured)
    if completion_histogram:
        measured = add_completion_histogram(measured)
    output.mkdir(parents=True, exist_ok=False)
    patched = output / source.name
    patched.write_text(measured)
    command = [
        "gcc", "-Wall", "-W", "-O2", "-g", "-DNDEBUG", "-D_GNU_SOURCE",
        "-D_LARGEFILE_SOURCE", "-D_FILE_OFFSET_BITS=64",
        "-I", str(upstream / "btreplay"), "-I", str(upstream), "-I", str(upstream / "btt"),
        str(patched), "-o", str(output / "btreplay"), "-laio", "-lrt", "-lpthread",
    ]
    with (output / "build.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    (output / "build.json").write_text(json.dumps({
        "command": command,
        "original_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "instrumented_source_sha256": hashlib.sha256(patched.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256((output / "btreplay").read_bytes()).hexdigest(),
        "reclaim_shutdown_fix": reclaim_shutdown_fix,
        "completion_histogram": completion_histogram,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=lambda path: Path(path).resolve())
    parser.add_argument("output", type=lambda path: Path(path).resolve())
    parser.add_argument("--reclaim-shutdown-fix", action="store_true",
                        help="Wake the AIO reclaimer when the sender reaches the last request")
    parser.add_argument("--completion-histogram", action="store_true",
                        help="Accumulate submit-to-observed-completion latency bins at 10, 20 and 30 us")
    options = parser.parse_args()
    build(options.upstream, options.output, options.reclaim_shutdown_fix, options.completion_histogram)
