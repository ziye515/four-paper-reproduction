"""Evaluate next-slot heat prediction with one training day's data replaced."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ppgan import grid, msr


def observations(windows, rng, n_rows, active_only=False):
    features, targets = [], []
    per_window = max(1, n_rows // len(windows))
    for grid_counts in windows:
        counts = grid_counts.sum(axis=0, dtype=np.int64)
        chunks, slots = counts.shape
        target = counts[:, 4:].ravel()
        active = np.flatnonzero(target > 0)
        inactive = np.flatnonzero(target == 0)
        if active_only:
            index = rng.choice(active, min(per_window, len(active)), replace=False)
        else:
            positive = min(per_window // 2, len(active))
            negative = min(per_window - positive, len(inactive))
            index = np.r_[rng.choice(active, positive, replace=False),
                          rng.choice(inactive, negative, replace=False)]
        row, period = np.unravel_index(index, (chunks, slots - 4))
        recent = counts[row[:, None], period[:, None] + np.arange(4)]
        predictors = np.column_stack((np.log1p(recent), row / chunks, period / (slots - 4)))
        features.append(predictors)
        targets.append(np.log1p(target[index]))
    return np.concatenate(features), np.concatenate(targets)


def evaluate(args):
    case = json.loads((args.run / "result.json").read_text())
    cfg = case["config"]
    _, chunks, slots = case["shape"]
    n_days = cfg["days"] - cfg["holdout"]
    grids, _, _ = grid(*msr(args.input), slots, cfg["slot_seconds"], chunks, n_days,
                       case["chunk_bytes"], cfg["cover"])
    with np.load(args.run / "samples.npz", allow_pickle=False) as data:
        fake, test = data["generated_counts"], data["heldout_counts"]
    if args.evaluation_half:
        half = len(test) // 2
        test = test[:half] if args.evaluation_half == "development" else test[half:]
    # Four training days plus two nonoverlapping windows from the fifth day.
    # Each synthetic window has the same shape as its substituted real window.
    sample_count = min(grids.shape[-1] // slots, len(fake))
    starts = np.arange(sample_count) * slots
    regular = [day[:, :, start:start + slots] for day in grids[:-1] for start in starts]
    replace = [grids[-1, :, :, start:start + slots] for start in starts]
    validation_x, validation_y = observations(test, np.random.default_rng(args.seed), args.rows, active_only=True)
    choices = {"real": regular + replace, "mixed": regular + list(fake[:sample_count])}
    report = {}
    for name, windows in choices.items():
        x, y = observations(windows, np.random.default_rng(args.seed + 1), args.rows)
        model = RandomForestRegressor(n_estimators=64, min_samples_leaf=6, max_depth=20,
                                      n_jobs=2, random_state=args.seed).fit(x, y)
        tree_predictions = np.stack([tree.predict(validation_x) for tree in model.estimators_])
        low, high = np.quantile(tree_predictions, [.05, .95], axis=0)
        prediction = tree_predictions.mean(axis=0)
        report[name] = {"train_rows": len(y), "active_test_rows": len(validation_y),
                        "active_hit_rate": float(((low <= validation_y) & (validation_y <= high)).mean()),
                        "mae_log_count": float(np.abs(prediction - validation_y).mean())}
    result = {"protocol": "Local RF interval proxy for Table 3. 90% tree-prediction interval in log-count space. "
              "Evaluate strictly positive held-out targets. Real and mixed models use identical held-out samples.",
              "source": str(args.run), "seed": args.seed, "training_days": n_days,
              "windows_replaced": sample_count, "reports": report,
              "mixed_minus_real_hit_rate": report["mixed"]["active_hit_rate"] - report["real"]["active_hit_rate"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "run", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=1204)
    p.add_argument("--rows", type=int, default=50_000)
    p.add_argument("--evaluation-half", choices=("development", "test"))
    evaluate(p.parse_args())
