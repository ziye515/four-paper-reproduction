"""Fit the unchanged JEDI and TRAGEN modelers after a native 10 GB warm-up."""
import argparse
import csv
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import shutil
import sys
import time

from bounded_run import bounded


WARMUP_KB = 10_000_000
POSITIVE_DISTANCE_KB = 200_000


def trace_rows(source, input_format):
    with gzip.open(source, "rt", newline="") as stream:
        if input_format == "systor":
            for row in csv.DictReader(stream):
                yield row["t"], int(row["offset"]), int(row["size"])
        else:
            try:
                for row in stream:
                    fields = row.split()
                    if (len(fields) > 9 and fields[5] == "Q" and fields[8] == "+"
                            and fields[7].isdigit() and fields[9].isdigit() and int(fields[9]) > 0):
                        yield fields[3], int(fields[7]), int(fields[9]) * 512
            except EOFError:
                # A byte-verified prefix can end between gzip blocks. The caller
                # still requires both a valid warm-up and the full target segment.
                return


def prepare(source, output, evaluation_rows, input_format, source_start_row=0):
    seen = set()
    footprint_kb = warmup_rows = emitted = 0
    origin = None
    with output.open("x", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        source_rows = islice(trace_rows(source, input_format), source_start_row, None)
        for row_index, (clock, address, size_bytes) in enumerate(source_rows, 1):
            timestamp = float(clock)
            if origin is None:
                origin = timestamp
            size = max(1, size_bytes // 1000)
            if address not in seen:
                seen.add(address)
                footprint_kb += size
            if not warmup_rows and footprint_kb >= WARMUP_KB:
                warmup_rows = row_index
            writer.writerow((int(timestamp - origin), address, size))
            emitted = row_index
            if warmup_rows and emitted == warmup_rows + evaluation_rows:
                break
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    address_unit = "byte offset" if input_format == "systor" else "512-byte sector index from Q events"
    return {"source": str(source), "input_format": input_format, "input_rows": emitted, "warmup_rows": warmup_rows,
            "source_start_row_zero_based": source_start_row,
            "rows_after_warmup": emitted - warmup_rows if warmup_rows else 0,
            "first_seen_footprint_kb": footprint_kb, "input_sha256": digest.hexdigest(),
            "coordinate_spec": f"Floor elapsed timestamp to integer seconds, use {address_unit} as ID, "
                               "floor sizes to decimal KB with one-KB minimum."}


def select_reuse_window(source, records, max_candidates, output):
    rows = trace_rows(source, "rocksdb")
    candidates = []
    start = 0
    for _ in range(max_candidates):
        seen = set()
        warm_kb = warm_rows = 0
        for _, address, size in rows:
            warm_rows += 1
            if address not in seen:
                seen.add(address)
                warm_kb += max(1, size // 1000)
            if warm_kb >= WARMUP_KB:
                break
        evaluation = list(islice(rows, records))
        positions = {}
        positive = repeats = 0
        for index, (_, address, size) in enumerate(evaluation):
            previous = positions.get(address)
            positions[address] = index
            if previous is None:
                continue
            repeats += 1
            distinct = {offset: max(1, size_bytes // 1000)
                        for _, offset, size_bytes in evaluation[previous + 1:index]}
            positive += sum(distinct.values()) + max(1, size // 1000) >= POSITIVE_DISTANCE_KB
        span = (int(float(evaluation[-1][0])) - int(float(evaluation[0][0]))) if evaluation else 0
        candidates.append({"source_start_row_zero_based": start, "warmup_rows": warm_rows,
                           "warmup_kb": warm_kb, "evaluation_rows": len(evaluation),
                           "within_window_repeats": repeats, "positive_distance_candidates": positive,
                           "span_seconds": span})
        if len(evaluation) < records:
            selected = None
            break
        if positive and span > 1:
            selected = start
            break
        start += warm_rows + records
    else:
        selected = None
    output.write_text(json.dumps({
        "rule": "Earliest disjoint native-warm-up plus evaluation segment with an estimated positive "
                "200 MB reuse-distance bucket from a repeat inside the evaluation and a span over one second.",
        "source": str(source), "candidates": candidates, "selected_start_row_zero_based": selected,
    }, indent=2) + "\n")
    return selected


def model(args, method, source_dir, executable, descriptor, report):
    out = args.output / method
    work = out / "work"
    descriptors = out / "descriptors"
    work.mkdir(parents=True)
    descriptors.mkdir()
    for file in (args.diffgen / "third_party" / source_dir).glob("*.py"):
        shutil.copy2(file, work / file.name)
    if not (work / "parser.py").exists():
        (work / "parser.py").write_text('"""Compatibility shim for an unused Python 3.9 import."""\n')
    command = [sys.executable, str(work / executable), str(args.output / "input.csv"), str(descriptors)]
    begin = time.monotonic()
    with (out / "modeler.log").open("x") as log:
        rc = bounded(["/bin/bash", "-c", 'cd "$1" && shift && exec "$@"', "modeler", str(work), *command],
                     args.timeout, log)
    result = {"method": method, "returncode": rc, "command": command, "seconds": time.monotonic()-begin, **report}
    if rc == 0:
        header = (descriptors / descriptor).read_text().splitlines()[0].split()
        result.update(native_descriptor_header=header, modelled_rows=int(float(header[0])),
                      descriptor_duration_seconds=float(header[3]) - float(header[2]))
        result["complete"] = (result["modelled_rows"] == report["rows_after_warmup"]
                              and result["descriptor_duration_seconds"] > 0)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "diffgen", "output"):
        p.add_argument(name, type=lambda path: Path(path).resolve())
    p.add_argument("--records", type=int, default=10_000)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--input-format", choices=("systor", "rocksdb"), default="systor")
    p.add_argument("--search-reuse-candidates", type=int, default=0)
    args = p.parse_args()
    if args.search_reuse_candidates < 0 or (args.search_reuse_candidates and args.input_format != "rocksdb"):
        p.error("reuse-window search is supported for RocksDB only")
    args.output.mkdir(parents=True)
    start = 0
    if args.search_reuse_candidates:
        start = select_reuse_window(args.source, args.records, args.search_reuse_candidates,
                                    args.output / "selection.json")
        if start is None:
            raise SystemExit("No segment satisfies the reuse screen in the supplied source")
    report = prepare(args.source, args.output / "input.csv", args.records, args.input_format, start)
    (args.output / "input.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if report["rows_after_warmup"] != args.records:
        raise SystemExit(f"Source exhausted before native warm-up and {args.records} measured rows")
    model(args, "JEDI", "Jedi", "popularity_traffic_modeler.py", "pfd.txt", report)
    model(args, "TRAGEN", "Tragen", "traffic_modeler.py", "fd.txt", report)
