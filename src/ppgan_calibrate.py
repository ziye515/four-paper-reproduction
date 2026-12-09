"""Training-only count calibration of saved PPGAN spatial-temporal scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from ppgan import grid, msr


def probabilities(values):
    """Stable empirical midranks with random tie breaking."""
    order = np.argsort(values, kind="stable")
    rank = np.empty(len(values), dtype=np.float64)
    rank[order] = (np.arange(len(values)) + .5) / len(values)
    return rank


def calibrate(args):
    base = json.loads((args.run / "result.json").read_text())
    cfg = base["config"]
    _, chunks, slots = base["shape"]
    train_days = cfg["days"] - cfg["holdout"]
    grids, _, records = grid(*msr(args.input), slots, cfg["slot_seconds"], chunks, train_days,
                             base["chunk_bytes"], cfg["cover"])
    with np.load(args.run / "samples.npz", allow_pickle=False) as data:
        scores = data["generated_normalized"]
        real, locations = data["heldout_counts"], data["heldout_day_and_slot"]
    rng = np.random.default_rng(args.seed)
    generated = np.empty(scores.shape, dtype=np.int64)
    windows = [(day, start) for day in range(train_days)
               for start in range(0, grids.shape[-1] - slots + 1, cfg["stride"])]
    address_profile = np.log1p(grids.mean(axis=(0, 3))).reshape(2, chunks, 1)
    address_rank = np.stack([probabilities(profile.ravel()) for profile in address_profile])
    selected = rng.choice(len(windows), size=len(scores), replace=len(scores) > len(windows))
    reference_locations = [windows[index] for index in selected]
    for k, (day, slot) in enumerate(reference_locations):
        ref = grids[day, :, :, slot:slot + slots]
        for channel in range(2):
            flat_score = scores[k, channel].ravel().astype(np.float64)
            tie = rng.random(len(flat_score)) * 1e-8
            if getattr(args, "per_address", False):
                order = np.argsort((flat_score + tie).reshape(chunks, slots), axis=1)
                np.put_along_axis(generated[k, channel], order, np.sort(ref[channel], axis=1), axis=1)
                continue
            ranks = probabilities(flat_score + tie).reshape(chunks, slots)
            rank_score = ranks + args.spatial_weight * address_rank[channel, :, None]
            order = np.argsort(rank_score, axis=None)
            generated[k, channel].ravel()[order] = np.sort(ref[channel], axis=None)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "samples.npz", generated_counts=generated,
                        generated_normalized=scores, heldout_counts=real, heldout_day_and_slot=locations)
    base["calibration"] = {"variant": "train-only quantile remapping of PPGAN scores with address prior",
                           "source_run": str(args.run), "seed": args.seed,
                           "spatial_weight": args.spatial_weight, "train_days": train_days,
                           "reference_day_and_slot": reference_locations,
                           "train_records_per_day": records.tolist()}
    if getattr(args, "per_address", False):
        base["calibration"]["variant"] = "train-only within-address temporal quantile remapping"
        base["calibration"].pop("spatial_weight")
    base["generated_stats"] = {
        "write_fraction": float(generated[:, 1].sum() / generated.sum()),
        "mean_counts": generated.mean(axis=(0, 2, 3)).tolist(),
        "std_counts": generated.std(axis=(0, 2, 3)).tolist(),
        "active_fraction": (generated > 0).mean(axis=(0, 2, 3)).tolist(),
    }
    (args.output / "result.json").write_text(json.dumps(base, indent=2, allow_nan=False) + "\n")
    print(json.dumps(base["generated_stats"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "input", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=3452)
    p.add_argument("--spatial-weight", type=float, default=.75)
    p.add_argument("--per-address", action="store_true",
                   help="Match each address block to its own training-window count distribution")
    calibrate(p.parse_args())
