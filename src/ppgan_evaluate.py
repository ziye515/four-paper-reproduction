"""Evaluate the saved PPGAN grids on moments, sparsity, CDFs and SIST."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from ppgan_sist import sist


def percent_error(actual, reference):
    return None if reference == 0 else abs(actual - reference) / reference * 100


def summary(grids):
    write = grids[:, 1]
    means = write.mean(axis=(1, 2))
    stds = write.std(axis=(1, 2))
    channel_totals = grids.sum(axis=(0, 2, 3))
    return dict(
        samples=len(grids),
        write_mean_min=float(means.min()),
        write_mean_max=float(means.max()),
        write_sd_min=float(stds.min()),
        write_sd_max=float(stds.max()),
        active_fraction=(grids > 0).mean(axis=(0, 2, 3)).tolist(),
        write_fraction=float(channel_totals[1] / channel_totals.sum()) if channel_totals.sum() else None,
        per_sample_total=grids.sum(axis=(1, 2, 3)).tolist(),
    )


def distances(x, y, rng, n=100_000, positive_only=False):
    def sample(a):
        flat = a.reshape(-1)
        if positive_only:
            flat = flat[flat > 0]
        if len(flat) > n:
            flat = flat[rng.choice(len(flat), n, replace=False)]
        return np.log1p(flat)
    a, b = sample(x), sample(y)
    if not len(a) or not len(b):
        return {"ks_log_counts": None, "wd_log_counts": None, "size_per_sampled_side": [len(a), len(b)]}
    return {"ks_log_counts": float(ks_2samp(a, b).statistic),
            "wd_log_counts": float(wasserstein_distance(a, b)),
            "size_per_sampled_side": [len(a), len(b)]}


def parts(a, b):
    values = np.asarray([sist(left, right) for left, right in zip(a, b)])
    return {"mean": float(values.mean()), "std": float(values.std()), "pairs": values.tolist()}


def plot_write_cdf(grids, figure):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    columns = min(2, len(grids))
    rows = (len(grids) + columns - 1) // columns
    plot, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.3 * rows), squeeze=False,
                             layout="constrained")
    for ax, (volume, (real, fake)) in zip(axes.flat, grids.items()):
        for label, batch, color in (("Held-out real", real, "#244a75"), ("Generated", fake, "#b55321")):
            counts = batch[:, 1].reshape(-1)
            values, frequency = np.unique(counts[counts > 0], return_counts=True)
            if len(values):
                ax.step(np.log1p(values), np.cumsum(frequency) / frequency.sum(), where="post",
                        label=label, color=color)
        ax.set(title=volume, xlabel="log(1 + writes per chunk and slot)", ylabel="Empirical cumulative probability",
               ylim=(0, 1.01))
        ax.grid(alpha=0.22)
        ax.legend(loc="lower right", frameon=False)
    for ax in list(axes.flat)[len(grids):]:
        ax.set_visible(False)
    figure.parent.mkdir(parents=True, exist_ok=True)
    plot.savefig(figure, dpi=170)
    plt.close(plot)


def evaluate(root, results, seed, figure=None):
    rng = np.random.default_rng(seed)
    grids = {}
    for case in sorted(root.iterdir()):
        path = case / "samples.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            grids[case.name] = tuple(data[key] for key in ("heldout_counts", "generated_counts"))
    if not grids:
        raise ValueError(f"no generated grids in {root}")
    workloads = {}
    for target, (real, fake) in grids.items():
        r, f = summary(real), summary(fake)
        real_real = parts(real[:, 1], np.roll(real[:, 1], 1, axis=0))
        matrix = {}
        for source, (source_real, source_fake) in grids.items():
            if source_fake.shape[1:] != fake.shape[1:]:
                continue
            pairs = parts(real[:, 1], source_fake[:, 1])
            pairs["normalized"] = pairs["mean"] / real_real["mean"]
            matrix[source] = pairs
            if source != target:
                pairs["real_to_other_real"] = parts(real[:, 1], source_real[:, 1])["mean"]
                pairs["real_to_other_real_normalized"] = pairs["real_to_other_real"] / real_real["mean"]
        errors = {k: percent_error(f[k], r[k]) for k in ("write_mean_min", "write_mean_max",
                                                        "write_sd_min", "write_sd_max")}
        no_writes = r["write_fraction"] is None or f["write_fraction"] is None
        write_gap = None if no_writes else abs(r["write_fraction"] - f["write_fraction"]) * 100
        write_cdf = distances(real[:, 1], fake[:, 1], rng)
        reference_cdf = distances(real[::2, 1], real[1::2, 1], rng)
        positive_cdf = distances(real[:, 1], fake[:, 1], rng, positive_only=True)
        positive_reference_cdf = distances(real[::2, 1], real[1::2, 1], rng, positive_only=True)
        target_sist = abs(1 - matrix[target]["normalized"])
        closest = len(matrix) > 1 and all(target_sist <= abs(1 - other["normalized"])
                                          for other in matrix.values())
        closer_than_other_real = len(matrix) > 1 and all(
            target_sist <= abs(1 - row["real_to_other_real_normalized"])
            for source, row in matrix.items() if source != target)
        workloads[target] = dict(real=r, generated=f, moment_errors_pct=errors,
                                 write_fraction_error_pp=write_gap, write_cdf=write_cdf,
                                 write_real_split_cdf=reference_cdf, sist_real_real=real_real,
                                 positive_write_cdf=positive_cdf, positive_real_split_cdf=positive_reference_cdf,
                                 sist_real_generated=matrix, same_workload_closest_to_real=closest,
                                 generated_closer_than_other_workloads_real=closer_than_other_real)
        print(json.dumps({"workload": target, "write_fraction_error_pp": write_gap,
                          "mean_and_sd_errors_pct": errors, "real_sparsity": r["active_fraction"],
                          "generated_sparsity": f["active_fraction"], "own_sist": matrix[target]["normalized"],
                          "own_sist_closest": closest}), flush=True)
    report = {"scope": "MSR/Tencent grids with local splits; write statistic extrema across individual grids",
              "seed": seed, "sist_protocol": "NAS 2022 approximation: normalized Haar level 3, 15% DTW band; "
              "paired samples in saved order, cyclic shift for same-workload real reference",
              "workloads": workloads}
    results.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if figure is not None:
        plot_write_cdf(grids, figure)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=1204)
    p.add_argument("--cdf-figure", type=Path)
    args = p.parse_args()
    evaluate(args.root, args.output, args.seed, args.cdf_figure)
