"""Calibrate short signed LBA jumps on the fitted SPC requests for each volume."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from accurate import source_indices, split_trace
from accurate_trace import read_trace


def run(args):
    meta = json.loads((args.run / "result.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**meta["config"])
    if cfg.schema != "spc" or getattr(cfg, "sampling_manifest", None):
        raise ValueError("this experiment uses an SPC source prefix")
    source, fields, ids = read_trace(args.input, cfg.schema, cfg.records)
    digest = hashlib.sha256(source.astype("<f8").tobytes()).hexdigest()
    if digest != meta["input_prefix_f64le_sha256"]:
        raise ValueError("input differs from the fitted source")
    fitted, _ = split_trace(source, cfg)
    indices, _ = split_trace(source_indices(len(source), None), cfg)
    time, unit, offset, size = (fields.index(name) for name in ("timestamp", "unit", "offset", "size"))
    with np.load(args.run / "trace.npz", allow_pickle=False) as artifact:
        bundle = {name: artifact[name] for name in artifact.files}
    if tuple(bundle["fields"]) != fields or bundle["id_values"].tolist() != ids:
        raise ValueError("volume codes or fields differ from the training source")
    original = bundle["generated"]
    ordered = np.argsort(original[:, time], kind="stable")
    result = original.copy()
    rng = np.random.default_rng(args.seed)
    threshold = args.short_kib * 2
    profiles = {}
    for code, identity in enumerate(ids):
        mask = fitted[:, unit] == code
        real_offsets = fitted[mask, offset].astype(np.int64)
        volumes = ordered[original[ordered, unit] == code]
        if len(real_offsets) < 2 or len(volumes) < 2:
            continue
        # Only use pairs known to have no omitted records from this volume.
        positions = np.searchsorted(np.flatnonzero(source[:, unit] == code), indices[mask, 0])
        jumps = np.diff(real_offsets)[np.diff(positions) == 1]
        short = jumps[np.abs(jumps) <= threshold]
        if not len(short):
            continue
        target_fraction = len(short) / len(jumps)
        current = original[volumes, offset].astype(np.int64)
        desired = round(target_fraction * (len(current) - 1))
        candidates = np.flatnonzero(np.abs(np.diff(current)) > threshold) + 1
        missing = min(max(0, desired - (len(current) - 1 - len(candidates))), len(candidates))
        proposed = np.sort(rng.choice(candidates, missing, replace=False))
        draws = rng.choice(short, missing)
        upper = int(np.max(fitted[mask, offset] + np.ceil(fitted[mask, size] / 512)))
        length = np.ceil(original[volumes[proposed], size] / 512).astype(np.int64)
        for index, jump, sectors in zip(proposed, draws, length):
            candidate = current[index - 1] + jump
            if 0 <= candidate <= upper - sectors:
                current[index] = candidate
        result[volumes, offset] = current
        profiles[identity] = {
            "training_pairs": len(jumps), "training_rate": target_fraction,
            "before": float(np.mean(np.abs(np.diff(original[volumes, offset])) <= threshold)),
            "after": float(np.mean(np.abs(np.diff(current)) <= threshold)),
        }
    unchanged = np.arange(len(fields)) != offset
    if not profiles or not np.array_equal(original[:, unchanged], result[:, unchanged]):
        raise ValueError("only the address field may change")
    bundle["generated"] = result
    meta["short_address_jumps"] = {"source_run": str(args.run), "threshold_kib": args.short_kib,
                                   "seed": args.seed, "profiles": profiles,
                                   "changed_offsets": int(np.sum(result[:, offset] != original[:, offset]))}
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "trace.npz", **bundle)
    (args.output / "result.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(meta["short_address_jumps"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--short-kib", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.short_kib < 1:
        parser.error("the jump threshold must be positive")
    run(args)
