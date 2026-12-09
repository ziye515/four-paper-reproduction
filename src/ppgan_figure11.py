"""Measure how Figure 11's unspecified near-zero cutoff affects CDF agreement."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp


def compare(path, cutoffs):
    cap = json.loads((path / "result.json").read_text())["train_log_cap"]
    with np.load(path / "samples.npz", allow_pickle=False) as data:
        real = data["heldout_counts"][:, 1]
        generated = data["generated_normalized"][:, 1]
    if len(real) != 16 or real.shape != generated.shape or cap <= 0:
        raise ValueError(f"expected paired sixteen-window grids in {path}")
    real = np.clip(np.rint(np.log1p(real) * (255 / cap)), 0, 255)
    generated = generated * 255
    results = {}
    for cutoff in cutoffs:
        observed = real[real > cutoff]
        synthetic = generated[generated > cutoff]
        difference = None
        if len(observed) and len(synthetic):
            difference = float(ks_2samp(observed, synthetic, method="asymp").statistic)
        results[str(cutoff)] = {
            "real_n": len(observed),
            "generated_n": len(synthetic),
            "difference": difference,
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    report = {
        "method": "Paired fixed sixteen windows. Real 8-bit quantized log intensities. "
                  "Generated continuous output scaled by 255. Both use the same strict cutoff.",
        "cases": {path.name: compare(path, (0, 20, 30, 32, 40)) for path in args.runs},
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
