"""Compare every public wdev volume on the shared calendar Friday."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path

import numpy as np

from ppgan import msr
from ppgan_mqsim import run_trace


def compare(source, friday, simulator, output, timeout):
    with gzip.open(source, "rt", newline="") as stream:
        first_tick = int(next(csv.reader(stream))[0])
    time, operation, address, size = msr(source)
    epoch = datetime(1601, 1, 1, tzinfo=timezone.utc)
    first = epoch + timedelta(microseconds=first_tick // 10)
    start = (friday - first).total_seconds()
    if not 0 <= start < start + 86400 <= time.max():
        raise ValueError(f"calendar Friday is outside the observed interval in {source}")
    selected = (time >= start) & (time < start + 86400)
    count = int(selected.sum())
    if not count:
        raise ValueError(f"no Friday I/O requests in {source}")
    replay = (time[selected] - start, operation[selected], address[selected], size[selected], count)
    profile = {
        "input": str(source), "first_request_utc": first.isoformat(), "friday_utc": friday.date().isoformat(),
        "whole_trace_records": len(time), "whole_trace_write_fraction": float(operation.mean()),
        "friday_records": count, "friday_write_fraction": float(operation[selected].mean()),
        "friday_bytes": int(size[selected].sum()), "max_address_bytes": int((address + size).max()),
    }
    result = run_trace(replay, simulator, output / "native", 100, 512, timeout, .999, False)
    profile["mqsim"] = result
    (output / "summary.json").write_text(json.dumps(profile, indent=2) + "\n")
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs=4, required=True)
    parser.add_argument("--friday", default="2007-02-23")
    parser.add_argument("--mqsim", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    friday = datetime.fromisoformat(args.friday).replace(tzinfo=timezone.utc)
    if friday.weekday() != 4 or friday.hour or friday.minute or friday.second or friday.microsecond:
        parser.error("--friday must be a calendar Friday as YYYY-MM-DD")
    args.output.mkdir(parents=True, exist_ok=False)
    failures = []
    for source in args.input:
        name = source.name.removesuffix(".csv.gz")
        try:
            profile = compare(source, friday, args.mqsim.resolve(), args.output / name, args.timeout)
            print(name, json.dumps(profile), flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(name)
            print(name, type(exc).__name__, str(exc), flush=True)
    if failures:
        raise SystemExit(f"incomplete Friday replays: {', '.join(failures)}")
