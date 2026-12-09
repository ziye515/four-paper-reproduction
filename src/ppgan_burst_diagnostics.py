"""Summarize short-interval arrival counts from emitted MQSim request files."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(path):
    clock = np.loadtxt(path, dtype=np.int64, usecols=0, ndmin=1)
    if not len(clock) or np.any(np.diff(clock) < 0):
        raise ValueError(f"expected sorted MQSim timestamps in {path}")
    stats = {}
    rows = np.arange(len(clock))
    for milliseconds in (1, 10, 100, 1000):
        width = milliseconds * 1_000_000
        _, occupancy = np.unique(clock // width, return_counts=True)
        end = np.searchsorted(clock, clock + width, side="left")
        stats[str(milliseconds)] = {
            "peak_sliding_requests": int(np.max(end - rows)),
            "p99_requests_per_nonempty_fixed_window": float(np.quantile(occupancy, 0.99)),
        }
    return {"rows": len(clock), "span_seconds": float((clock[-1] - clock[0]) / 1e9),
            "rates_by_window": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("traces", nargs="+", metavar="NAME=REQUESTS.TRACE")
    args = parser.parse_args()
    inputs = [item.split("=", 1) for item in args.traces]
    if any(len(item) != 2 for item in inputs) or len({item[0] for item in inputs}) != len(inputs):
        parser.error("each trace requires a unique NAME=REQUESTS.TRACE")
    result = {name: summarize(Path(path)) for name, path in inputs}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
