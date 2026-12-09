"""Compare published write-grid moments with count and gray-level statistics."""

import argparse
import json
from pathlib import Path

import numpy as np


# Ordered by mean minimum/maximum, then standard deviation minimum/maximum.
REFERENCE = {
    "usr_0": ((1.14, 1.44, 10.91, 12.21), (1.07, 1.39, 10.38, 11.61)),
    "proj_0": ((1.07, 2.06, 10.36, 16.25), (1.05, 2.01, 10.11, 16.00)),
    "hm_0": ((2.46, 3.48, 14.27, 17.59), (2.58, 3.40, 14.32, 16.62)),
    "wdev_0": ((1.14, 1.21, 9.93, 10.27), (1.09, 1.21, 9.53, 10.04)),
    "10029": ((5.85, 7.13, 22.94, 26.94), (6.30, 7.46, 23.44, 26.10)),
    "10039": ((1.81, 3.36, 12.86, 17.12), (1.82, 3.59, 12.75, 17.43)),
}


def moments(matrix):
    means = matrix.mean(axis=(1, 2))
    deviations = matrix.std(axis=(1, 2))
    return np.array([means.min(), means.max(), deviations.min(), deviations.max()])


def compare(path, workload=None):
    cap = json.loads((path / "result.json").read_text())["train_log_cap"]
    values = []
    with np.load(path / "samples.npz", allow_pickle=False) as grids:
        for field, paper in zip(("heldout_counts", "generated_counts"),
                                REFERENCE[workload or path.name], strict=True):
            raw = grids[field][:, 1]
            if len(raw) != 16:
                raise ValueError(f"Table 1 uses sixteen samples, got {len(raw)} from {path}")
            levels = np.clip(np.rint(np.log1p(raw) * (255 / cap)), 0, 255).astype(np.uint8)
            measured = {"counts": moments(raw), "gray_levels": moments(levels)}
            values.append({
                "paper": paper, **{key: vector.tolist() for key, vector in measured.items()},
                "mean_absolute_relative_error": {
                    key: float(np.mean(np.abs(vector / paper - 1))) for key, vector in measured.items()},
            })
    return {"source": str(path), "training_log_cap": cap, "real": values[0], "generated": values[1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    result = {
        "columns": ["mean_min", "mean_max", "sd_min", "sd_max"],
        "scope": "Table 1 over full write grids. Gray levels use the same 8-bit transform as training. "
                 "Tencent 10029 and 10039 are workload substitutes for TC1 and TC2.",
        "comparisons": [compare(path) for path in args.runs],
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
