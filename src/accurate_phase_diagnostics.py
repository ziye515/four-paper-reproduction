"""Compare ordered trace profiles across idle gaps found in the training split."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from accurate import read_trace, split_trace
from accurate_btreplay import prepare_requests


def summarize(trace, fields, bounds, schema, capacity):
    timestamp, operation, offset, size = (
        fields.index(name) for name in ("timestamp", "opcode", "offset", "size"))
    trace = trace[np.argsort(trace[:, timestamp], kind="stable")]
    _, requests = prepare_requests(trace, fields, schema, capacity)
    sections = np.searchsorted(bounds, trace[:, timestamp])
    phases = []
    for phase in range(len(bounds) + 1):
        row = {"phase": phase}
        for op, name in enumerate(("read", "write")):
            keep = (sections == phase) & (trace[:, operation] == op)
            row[name] = {
                "requests": int(keep.sum()),
                "sectors": int(requests["length"][keep].sum() // 512),
                "mean_original_size_bytes": float(trace[keep, size].mean()) if keep.any() else None,
            }
        phases.append(row)
    return {
        "rows": len(trace), "mean_original_size_bytes": float(trace[:, size].mean()),
        "same_op_adjacent": float(np.mean(np.diff(trace[:, operation]) == 0)),
        "same_offset_adjacent": float(np.mean(np.diff(trace[:, offset]) == 0)),
        "phases": phases,
    }


def run(args):
    metadata = json.loads((args.phase_run / "result.json").read_text())
    config = SimpleNamespace(**metadata["config"])
    records = config.records
    original, fields, ids = read_trace(args.input, config.schema, records)
    if len(ids) != 1:
        raise ValueError("this diagnostic expects a single volume")
    timestamp = fields.index("timestamp")
    training, validation = split_trace(original, config)
    calibration = metadata["calibration"]
    bounds = calibration["training_phase_boundary_timestamps"]["0"]
    gaps = np.diff(np.sort(training[:, timestamp]))
    traces = {"real": original, "train": training, "heldout": validation}
    for run_dir in args.run:
        with np.load(run_dir / "trace.npz", allow_pickle=False) as artifact:
            if tuple(artifact["fields"]) != fields or len(artifact["generated"]) < records:
                raise ValueError(f"invalid trace in {run_dir}")
            traces[run_dir.name] = artifact["generated"][:records]
    result = {
        "input": str(args.input), "capacity_gib": args.capacity_gib,
        "timestamp_boundaries": bounds,
        "training_idle_gaps_seconds": gaps[gaps >= calibration["phase_idle_seconds"]].tolist(),
        "trace_statistics": {name: summarize(trace, fields, bounds, config.schema, args.capacity_gib * 2**30)
                             for name, trace in traces.items()},
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("input", "phase-run", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--run", action="append", default=[], type=Path)
    parser.add_argument("--capacity-gib", type=int, default=256)
    args = parser.parse_args()
    if args.capacity_gib < 1:
        parser.error("capacity must be positive")
    run(args)
