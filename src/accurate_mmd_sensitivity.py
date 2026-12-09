"""Audit how the LLGAN model comparison depends on MMD scoring choices."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist

from accurate import TraceCodec, split_trace
from accurate_trace import read_trace


METHODS = ("LLGAN", "OGAN", "LCGAN", "WLCGAN", "WLLGAN")
FIELD_SETS = {"all": None, "operation_address_size": ("opcode", "offset", "size")}
BANDWIDTH_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
SPLIT_SETTINGS = ("schema", "records", "split", "split_seed", "split_steps", "train_fraction")


def kernel_means(distances, bandwidths, same_sample=False):
    denominator = distances.size - (len(distances) if same_sample else 0)
    diagonal = len(distances) if same_sample else 0
    return np.array([(np.exp(distances / (-2 * bandwidth)).sum() - diagonal) / denominator
                     for bandwidth in bandwidths])


def evaluate(args):
    configs = {}
    for method in METHODS:
        run = args.training / f"{args.dataset}-{method}"
        configs[method] = json.loads((run / "result.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**configs["LLGAN"]["config"])
    if not 0 < cfg.records <= args.suffix_start < args.records:
        raise ValueError("suffix must follow the fitted prefix")
    fitted, fields, fit_ids = read_trace(args.input, cfg.schema, cfg.records)
    raw, suffix_fields, suffix_ids = read_trace(args.input, cfg.schema, args.records, omit_response=True)
    if suffix_ids[:len(fit_ids)] != fit_ids:
        raise ValueError("independent suffix uses different prefix volume codes")
    digest = hashlib.sha256(fitted.astype("<f8").tobytes()).hexdigest()
    for method, run in configs.items():
        if (run["input_prefix_f64le_sha256"] != digest or
                any(run["config"][key] != getattr(cfg, key) for key in SPLIT_SETTINGS)):
            raise ValueError(f"{method} was fitted on a different input or split")
    train, valid = split_trace(fitted, cfg)
    references = {"prefix_holdout": valid, "independent_suffix": raw[args.suffix_start:]}
    number = min(args.sample, min(len(rows) // 2 for rows in references.values()), len(train))
    rng = np.random.default_rng(args.seed)
    real_indices = {scope: [rng.choice(len(rows), number * 2, replace=False) for _ in range(args.repeats)]
                    for scope, rows in references.items()}
    generated_indices = {
        scope: [rng.choice(count, number, replace=False) for _ in range(args.repeats)]
        for scope, count in (("prefix_holdout", args.records),
                             ("independent_suffix", args.records - args.suffix_start))
    }
    train_draws = [rng.choice(len(train), number, replace=False) for _ in range(args.repeats)]
    calibration_pairs = rng.integers(len(train), size=(8 * number, 2))
    samples = {}
    for method in METHODS:
        run = args.training / f"{args.dataset}-{method}"
        with np.load(run / "trace.npz", allow_pickle=False) as saved:
            if tuple(saved["fields"]) != fields or saved["id_values"].tolist() != fit_ids:
                raise ValueError(f"{method} has incompatible fields or volume codes")
            generated = saved["generated"][:args.records]
            if len(generated) != args.records:
                raise ValueError(f"{method} has only {len(generated)} generated requests")
        order = np.argsort(generated[:, fields.index("timestamp")], kind="stable")[args.suffix_start:]
        samples[method] = {
            "prefix_holdout": [generated[index] for index in generated_indices["prefix_holdout"]],
            "independent_suffix": [generated[order[index]] for index in generated_indices["independent_suffix"]],
        }

    result = {"dataset": args.dataset, "input": str(args.input), "fitted_prefix_sha256": digest,
              "suffix_interval_1based": [args.suffix_start + 1, args.records], "seed": args.seed,
              "sample_rows_per_side": number, "bandwidth_sigma_squared_factors": BANDWIDTH_FACTORS,
              "references": {}, "scope": "Holdout from the fitted source prefix and a separate suffix. "
              "All fitted fields are scored on the prefix. The suffix uses compatible fields, "
              "omitting Systor response time where the source contains missing values. "
              "Generated suffix is selected by stable timestamp order. The training reference "
              "is sampled without replacement. All models share rows and bandwidth within each test."}
    for label, subset in FIELD_SETS.items():
        field_results = {"scores": {}}
        for scope, rows in references.items():
            real_fields = fields if scope == "prefix_holdout" else suffix_fields
            selected = real_fields if subset is None else subset
            columns = [fields.index(name) for name in selected]
            real_columns = [real_fields.index(name) for name in selected]
            codec = TraceCodec(train[:, columns], selected.index("opcode"), "minmax")
            trained = codec.encode(train[:, columns])
            paired = trained[calibration_pairs]
            median = np.median(np.square(paired[:, 0] - paired[:, 1]).sum(axis=1))
            bandwidths = max(float(median), 1e-12) * np.array(BANDWIDTH_FACTORS)
            trials = []
            for repeat, selected_rows in enumerate(real_indices[scope]):
                a, c = np.split(codec.encode(rows[selected_rows][:, real_columns]), 2)
                aa = kernel_means(cdist(a, a, "sqeuclidean"), bandwidths, same_sample=True)
                other_samples = {"real_vs_real": c, "real_vs_train": trained[train_draws[repeat]]}
                other_samples.update({method: codec.encode(samples[method][scope][repeat][:, columns])
                                      for method in METHODS})
                trial = {}
                for name, b in other_samples.items():
                    bb = kernel_means(cdist(b, b, "sqeuclidean"), bandwidths, same_sample=True)
                    ab = kernel_means(cdist(a, b, "sqeuclidean"), bandwidths)
                    trial[name] = (aa + bb - 2 * ab).tolist()
                trials.append(trial)
            mmd2 = {name: np.mean([trial[name] for trial in trials], axis=0)
                    for name in trials[0]}
            field_results["scores"][scope] = {
                "fields": selected, "sigma_squared": bandwidths.tolist(),
                "mmd2_trials": trials, "mmd2_mean": {name: values.tolist() for name, values in mmd2.items()},
                "mmd_mean": {name: np.sqrt(np.maximum(0, [trial[name] for trial in trials])).mean(axis=0).tolist()
                             for name in mmd2},
                "lowest_mmd2_model": [min(METHODS, key=lambda method: mmd2[method][i])
                                      for i in range(len(bandwidths))],
            }
        result["references"][label] = field_results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    for arg in ("input", "training", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--records", type=int, required=True)
    parser.add_argument("--suffix-start", type=int, default=600000)
    parser.add_argument("--sample", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if min(args.records, args.repeats) < 1 or args.sample < 4:
        parser.error("positive record and repeat counts and at least four samples are required")
    evaluate(args)
