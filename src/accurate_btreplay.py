"""Replay SPC, Systor or K5Cloud as btreplay 1.0.0 input on a dedicated loop file."""
import argparse
from contextlib import contextmanager
import fcntl
from itertools import permutations
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time

import numpy as np

from accurate_trace import read_trace
from accurate_cache import generated_window
from accurate_replay import align_volume_codes, request_queue


def prepare_requests(trace, fields, schema, capacity, *, merge_units=False):
    timestamp = fields.index("timestamp")
    ordered = trace[np.argsort(trace[:, timestamp], kind="stable")]
    requests = request_queue(ordered, fields, 512 if schema == "spc" else 1, capacity, 512,
                             merge_units=merge_units)
    ns = np.rint((ordered[:, timestamp] - ordered[0, timestamp]) * 1e9).astype(np.int64)
    return ns, requests


def encode(path, ns, requests, bunch_window_ns=10_000_000):
    bunches = []
    first = 0
    for index, value in enumerate(ns):
        if index - first >= 8 or (bunch_window_ns and value - ns[first] > bunch_window_ns):
            bunches.append((first, index))
            first = index
    bunches.append((first, len(requests)))
    with path.open("xb") as f:
        f.write(struct.pack("<4Q", 0x10000, 0, len(bunches), len(requests)))
        for first, end in bunches:
            f.write(struct.pack("<2Q", end-first, ns[first]))
            for row in requests[first:end]:
                f.write(struct.pack("<2QI4x", int(row["offset"]) // 512, int(row["length"]), 1-int(row["write"])))
    sectors = requests["length"] // 512
    writing = requests["write"] == 1
    return {"requests": len(requests), "bunches": len(bunches), "span_seconds": float(ns[-1] * 1e-9),
            "writes": int(writing.sum()), "read_sectors": int(sectors[~writing].sum()),
            "written_sectors": int(sectors[writing].sum())}


def block_stats(device_name):
    counters = [int(value) for value in (Path("/sys/class/block") / device_name / "stat").read_text().split()]
    return dict(read_requests=counters[0], read_sectors=counters[2],
                write_requests=counters[4], written_sectors=counters[6])


def block_latency_histogram(trace):
    """Match unambiguous full block request completions at the loop device."""
    line_pattern = re.compile(
        r"\s(\d+)\.(\d+): block_rq_(issue|complete): \d+,\d+ ([RW])\S* "
        r"(?:\d+ )?\([^)]*\) (\d+) \+ (\d+) .*$")
    pending = {}
    bins = [0, 0, 0, 0]
    issued = completed = ambiguous = unmatched = failed = 0
    for line in trace.splitlines():
        match = line_pattern.search(line)
        if not match:
            continue
        seconds, fraction, event, operation, sector, count = match.groups()
        if int(count) == 0:
            continue
        when = int(seconds) * 10**9 + int(fraction.ljust(9, "0")[:9])
        key = (operation, sector, count)
        if event == "issue":
            issued += 1
            previous, _, depth = pending.get(key, (when, False, 0))
            pending[key] = (previous, depth > 0, depth + 1)
            continue
        completed += 1
        observed = pending.pop(key, None)
        if observed is None:
            unmatched += 1
            continue
        start, overlap, depth = observed
        if depth > 1:
            pending[key] = start, True, depth - 1
        if overlap:
            ambiguous += 1
        elif not line.endswith("[0]") or when < start:
            failed += 1
        else:
            latency = when - start
            bins[sum(latency > limit for limit in (10_000, 20_000, 30_000))] += 1
    entries = re.search(r"entries-in-buffer/entries-written:\s*(\d+)/(\d+)", trace)
    return {"bins": bins, "issued": issued, "completed": completed,
            "unmatched_completions": unmatched, "ambiguous_completions": ambiguous,
            "failed_completions": failed, "unmatched_issues": sum(v[2] for v in pending.values()),
            "lost_events": int(entries[2]) - int(entries[1]) if entries else None}


@contextmanager
def capture_block_latency(device, instrumented):
    if not instrumented:
        yield None
        return
    device_id = os.stat(device).st_rdev
    kernel_id = (os.major(device_id) << 20) | os.minor(device_id)
    instance = Path("/sys/kernel/tracing/instances") / f"llgan-replay-{os.getpid()}"
    instance.mkdir()
    try:
        (instance / "tracing_on").write_text("0")
        (instance / "trace_clock").write_text("global")
        (instance / "buffer_size_kb").write_text("512")
        for event in ("block_rq_issue", "block_rq_complete"):
            directory = instance / "events/block" / event
            (directory / "filter").write_text(f"dev == {kernel_id}")
            (directory / "enable").write_text("1")
        (instance / "tracing_on").write_text("1")
        yield instance
    finally:
        (instance / "tracing_on").write_text("0")
        instance.rmdir()


def fill_backend(file, capacity, traces, sparse_precondition):
    block = np.random.default_rng(1204).bytes(2**20)
    if not sparse_precondition:
        os.posix_fallocate(file.fileno(), 0, capacity)
        for _ in range(capacity // len(block)):
            file.write(block)
        return capacity
    file.truncate(capacity)
    requests = np.concatenate([rows for _, rows in traces.values()])
    start = requests["offset"] // 4096 * 4096
    end = (requests["offset"] + requests["length"] + 4095) // 4096 * 4096
    order = np.argsort(start, kind="stable")
    start, end = start[order], np.maximum.accumulate(end[order])
    cuts = np.flatnonzero(start[1:] > end[:-1]) + 1
    extent_start = start[np.r_[0, cuts]]
    extent_end = end[np.r_[cuts - 1, len(end) - 1]]
    for begin, finish in zip(extent_start.tolist(), extent_end.tolist()):
        file.seek(begin)
        for offset in range(begin, finish, len(block)):
            file.write(block[:min(finish - offset, len(block))])
    return int((extent_end - extent_start).sum())


def replay_schedule(labels, repetitions):
    labels = tuple(labels)
    if len(labels) == 4:
        # Each method occupies each position once and precedes each other method once.
        orders = [tuple(labels[(shift + index) % 4] for index in (0, 1, 3, 2))
                  for shift in range(4)]
    else:
        orders = list(permutations(labels))
        if len(labels) == 3 and repetitions % 6 == 3:
            orders = [orders[index] for index in (0, 3, 4, 1, 2, 5)]
    return [orders[index % len(orders)] for index in range(repetitions)]


def run(args):
    if os.geteuid() != 0:
        raise PermissionError("a private loop device requires root in the guest")
    info = json.loads((args.run / "result.json").read_text())
    schema = info["config"]["schema"]
    raw, fields, real_ids = read_trace(args.input, schema, args.real_start_record + args.records,
                                      omit_response=True)
    raw = raw[args.real_start_record:]
    if args.drop_empty_real:
        raw = raw[raw[:, fields.index("size")] != 0]
    replay_records = len(raw)
    if not replay_records:
        raise ValueError("no positive-size requests to replay")
    capacity = args.file_mib * 2**20
    traces = {"real": prepare_requests(raw, fields, schema, capacity, merge_units=args.merge_units)}
    runs = {"generated": args.run, **dict(args.compare_run)}
    generated_inputs = {}
    generated_ids = set()
    for name, path in runs.items():
        with np.load(path / "trace.npz", allow_pickle=False) as data:
            generated_fields = tuple(data["fields"].tolist())
            necessary = set(fields) if not args.merge_units else {"timestamp", "opcode", "offset", "size"}
            if not necessary.issubset(generated_fields):
                raise ValueError(f"generated trace has incompatible records or fields: {path}")
            candidate_records = args.records if args.generated_start_record is not None else replay_records
            generated = generated_window(data["generated"], generated_fields, candidate_records,
                                         start=args.generated_start_record, block_records=args.generated_block_records)
            if len(generated) != candidate_records:
                raise ValueError(f"short trace: {path}")
            generated = generated[:replay_records]
            ids = data["id_values"].tolist() if "id_values" in data else []
        if not ids and not (args.legacy_volume_order or args.merge_units):
            raise ValueError(f"missing id_values in {path}; --legacy-volume-order permits local ordinal codes")
        generated_ids.update(ids)
        generated_inputs[name] = (generated, generated_fields, ids)
    canonical_ids = real_ids + sorted(generated_ids.difference(real_ids))
    for name, (generated, generated_fields, ids) in generated_inputs.items():
        if not (args.legacy_volume_order or args.merge_units):
            generated = align_volume_codes(generated, generated_fields, ids, canonical_ids)
        traces[name] = prepare_requests(generated, generated_fields, schema, capacity, merge_units=args.merge_units)
    if args.real_control:
        traces["real-control"] = traces["real"]
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {name: [] for name in traces}
    replay_orders = replay_schedule(reports, args.repetitions)
    scratch_root = args.backend_directory or args.output
    with tempfile.TemporaryDirectory(prefix="btreplay-loop-", dir=scratch_root) as folder:
        scratch = Path(folder).resolve()
        backend = scratch / "scratch.bin"
        with backend.open("xb") as empty:
            filled_bytes = fill_backend(empty, capacity, traces, args.sparse_precondition)
            empty.flush()
            os.fsync(empty.fileno())
        device = subprocess.check_output(["losetup", "--find", "--show", "--direct-io=on", str(backend)], text=True).strip()
        if not re.fullmatch(r"/dev/loop[0-9]+", device):
            raise ValueError("expected a newly allocated loop block device")
        try:
            attached = subprocess.check_output(["losetup", "--list", "--noheadings", "--output", "BACK-FILE", device],
                                               text=True).strip()
            if Path(attached).resolve() != backend or not scratch.is_relative_to(scratch_root):
                raise ValueError("loop backing file does not match the generated experiment file")
            devname = Path(device).name
            direct_io = (Path("/sys/class/block") / devname / "loop/dio").read_text().strip() == "1"
            backing_filesystem = subprocess.check_output(
                ["findmnt", "-n", "-o", "FSTYPE", "-T", str(backend)], text=True).strip()
            inputs = {}
            for name, (ns, requests) in traces.items():
                (args.output / name).mkdir()
                record = args.output / name / f"{devname}.replay.0"
                stats = encode(record, ns, requests, args.bunch_window_us * 1000)
                inputs[name] = stats
                (args.output / name / "input.json").write_text(json.dumps(stats, indent=2) + "\n")
            for repeat, order in enumerate(replay_orders):
                for name in order:
                    records = args.output / name
                    args0 = [str(args.executable), "-d", str(records), "-W", "-v"]
                    args0 += ["-x", str(args.acceleration)] if args.acceleration else ["-N"]
                    args0.append(devname)
                    before = block_stats(devname)
                    log_path = args.output / f"{repeat+1}-{name}.log"
                    with capture_block_latency(device, args.block_latency) as capture:
                        began = time.perf_counter()
                        with log_path.open("xb") as log:
                            subprocess.run(args0, check=True, timeout=args.timeout, stdout=log, stderr=subprocess.STDOUT,
                                           cwd=records)
                        elapsed = time.perf_counter() - began
                        if capture is not None:
                            (capture / "tracing_on").write_text("0")
                            trace = (capture / "trace").read_text()
                            (args.output / f"{repeat+1}-{name}.block-trace.txt").write_text(trace)
                    after = block_stats(devname)
                    completed = {field: after[field] - before[field] for field in before}
                    report = {"command": args0, "seconds": elapsed, "iops": replay_records / elapsed,
                              "loop_block_counter_delta": completed}
                    if args.block_latency:
                        report["loop_issue_to_complete"] = block_latency_histogram(trace)
                    if args.instrumented:
                        log_text = log_path.read_text(errors="replace")
                        timing = re.findall(r"^MEASURED_BTREPLAY_NS (\d+) (\d+)$",
                                            log_text, re.MULTILINE)
                        if len(timing) != 1:
                            raise ValueError(f"missing or ambiguous replay timing: {log_path}")
                        submission, completion = map(int, timing[0])
                        if not 0 < submission <= completion <= elapsed * 1e9:
                            raise ValueError(f"invalid replay timing: {log_path}")
                        report.update(submission_seconds=submission * 1e-9,
                                      completion_seconds=completion * 1e-9,
                                      completion_iops=replay_records * 1e9 / completion)
                        histograms = re.findall(r"^MEASURED_BTREPLAY_LATENCY_BINS (\d+) (\d+) (\d+) (\d+)$",
                                                log_text, re.MULTILINE)
                        if histograms:
                            if len(histograms) != 1 or sum(map(int, histograms[0])) != replay_records:
                                raise ValueError(f"invalid AIO latency histogram: {log_path}")
                            report["observed_aio_latency_bin_counts"] = list(map(int, histograms[0]))
                    # The guest can probe the block device with extra reads.
                    if (completed["read_sectors"] < inputs[name]["read_sectors"] or
                            completed["written_sectors"] != inputs[name]["written_sectors"]):
                        (args.output / "counter-mismatch.json").write_text(
                            json.dumps({"input": inputs[name], "replay": report}, indent=2) + "\n")
                        raise ValueError(f"block counters disagree with encoded sectors for {name} replay")
                    reports[name].append(report)
                if args.progress:
                    payload = dict(rounds=repeat+1, requested_rounds=args.repetitions,
                                   replay_records=replay_records, reports=reports)
                    tmp = args.progress.with_suffix(".partial")
                    tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
                    tmp.replace(args.progress)
        finally:
            subprocess.run(["losetup", "--detach", device], check=True)
    actual = float(np.median([row["iops"] for row in reports["real"]]))
    comparisons = {}
    for name in reports:
        if name == "real":
            continue
        generated = float(np.median([row["iops"] for row in reports[name]]))
        paired_error = [abs(synthetic["iops"] / observed["iops"] - 1)
                        for observed, synthetic in zip(reports["real"], reports[name])]
        comparisons[name] = {"iops_relative_error": abs(actual - generated) / actual,
                             "paired_absolute_iops_relative_errors": paired_error,
                             "median_iops": generated}
        if args.instrumented:
            median_real, median_generated = (
                float(np.median([row["completion_iops"] for row in reports[label]]))
                for label in ("real", name))
            comparisons[name]["internal_completion"] = {
                "real_median_iops": median_real, "generated_median_iops": median_generated,
                "iops_relative_error": abs(median_real - median_generated) / median_real,
                "paired_absolute_iops_relative_errors": [
                    abs(synthetic["completion_iops"] / observed["completion_iops"] - 1)
                    for observed, synthetic in zip(reports["real"], reports[name])],
            }
    result = {"protocol": "Upstream btreplay 1.0.0 AIO on an isolated WSL loop block device",
              "config": {k: str(v) if isinstance(v, Path) else v
                         for k, v in vars(args).items() if k != "compare_run"},
              "notes": "I/O sizes aligned to 512-byte sectors, addresses folded into the loop device. "
                       "Preserve request times at the chosen scale or elide stalls when acceleration is zero. "
                       "Wall time includes btreplay initialization and termination. "
                       "Loop counters verify the write-sector total and a lower bound on read sectors.",
              "backend_logical_bytes": capacity, "backend_preconditioned_bytes": filled_bytes,
              "backend_filesystem": backing_filesystem, "loop_direct_io": direct_io,
              "replay_records": replay_records, "zero_size_real_records_dropped": args.records - replay_records,
              "volume_mapping": {"mode": ("merged" if args.merge_units else
                                          "local ordinals" if args.legacy_volume_order else "original IDs"),
                                 "real_id_order": real_ids, "canonical_id_order": canonical_ids,
                                 "generated_id_order": {name: ids for name, (*_, ids) in generated_inputs.items()}},
              "iops_relative_error": comparisons["generated"]["iops_relative_error"],
              "paired_absolute_iops_relative_errors": comparisons["generated"]["paired_absolute_iops_relative_errors"],
              "source_runs": {name: str(path) for name, path in runs.items()},
              "real_median_iops": actual, "comparisons": comparisons, "orders": replay_orders, "reports": reports}
    if args.generated_start_record is not None:
        result["generated_record_interval_1based"] = [args.generated_start_record + 1,
                                                       args.generated_start_record + replay_records]
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for path in args.output.rglob("*"):
        os.chown(path, args.owner, -1)
    os.chown(args.output, args.owner, -1)
    print(json.dumps({"iops_relative_error": result["iops_relative_error"], "comparisons": comparisons}), flush=True)


def named_run(value):
    name, separator, path = value.partition("=")
    if not separator or not path or name in {"real", "generated", "real-control"} or not re.fullmatch(r"[a-z0-9_-]+", name):
        raise argparse.ArgumentTypeError("expected a lowercase NAME=RUN with a non-reserved name")
    return name, Path(path).resolve()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "run", "output", "executable"):
        p.add_argument("--" + key, required=True, type=lambda x: Path(x).resolve())
    p.add_argument("--records", type=int, default=60_000)
    p.add_argument("--generated-block-records", type=int, default=0,
                   help="Concatenate periods of this many generated requests before timestamp sorting.")
    p.add_argument("--real-start-record", type=int, default=0,
                   help="Skip this many source records before choosing the real replay window.")
    p.add_argument("--generated-start-record", type=int,
                   help="Skip this many generated requests in stable timestamp order within the candidate prefix.")
    p.add_argument("--compare-run", action="append", type=named_run, default=[],
                   help="Alternate additional NAME=RUN traces against the shared real trace.")
    p.add_argument("--real-control", action="store_true",
                   help="Replay a byte-identical copy of the real input as a separate control in each round")
    p.add_argument("--legacy-volume-order", action="store_true",
                   help="Recreate older replay inputs that folded each trace's local volume order separately.")
    p.add_argument("--merge-units", action="store_true",
                   help="Apply a shared single address space to both real and synthetic input")
    p.add_argument("--drop-empty-real", action="store_true",
                   help="Skip zero-sized real requests and replay the same request count for every method")
    p.add_argument("--instrumented", action="store_true",
                   help="Also measure AIO completion timing from an instrumented btreplay binary.")
    p.add_argument("--block-latency", action="store_true",
                   help="Sample loop issue-to-completion latency in a private tracefs instance.")
    p.add_argument("--file-mib", type=int, default=256)
    p.add_argument("--backend-directory", type=lambda path: Path(path).resolve(),
                   help="Parent for the temporary backing file. Replay evidence stays under --output.")
    p.add_argument("--sparse-precondition", action="store_true",
                   help="Write data to the union of extents touched by either trace")
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--progress", type=Path, default=None, help="Atomically save each completed three-way round")
    p.add_argument("--bunch-window-us", type=int, default=10_000,
                   help="Maximum request span in each eight-request bunch. Zero uses count only.")
    p.add_argument("--acceleration", type=int, default=0)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--owner", type=int, default=1000)
    args = p.parse_args()
    if len(dict(args.compare_run)) != len(args.compare_run):
        p.error("comparison names must be unique")
    comparisons = len(args.compare_run) + args.real_control
    if comparisons > 2 or (comparisons == 2 and args.repetitions % 4):
        p.error("four-way replay requires a multiple of four repetitions")
    if args.merge_units and args.legacy_volume_order:
        p.error("choose merged addresses or legacy volume mapping")
    capacity_limit = 262144 if args.sparse_precondition else 4096
    if (min(args.records, args.repetitions, args.timeout, args.owner) <= 0 or not 16 <= args.file_mib <= capacity_limit
            or min(args.acceleration, args.bunch_window_us, args.real_start_record,
                   args.generated_block_records) < 0
            or (args.generated_start_record is not None and args.generated_start_record < 0)):
        p.error("invalid replay parameters")
    if os.geteuid() != 0:
        p.error("a private loop device requires root in the guest")
    with Path("/run/llgan-btreplay.lock").open("a") as replay_lock:
        fcntl.flock(replay_lock, fcntl.LOCK_EX)
        run(args)
