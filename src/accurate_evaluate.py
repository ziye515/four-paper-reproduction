"""Re-evaluate saved GAN traces with a fixed held-out scale and sample pairs."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from accurate import TraceCodec, mmd, read_trace, source_indices, split_trace
from accurate_replay import align_volume_codes


def rbf_mmd2(a, b, sigma2):
    def kernel_sum(x, y):
        return sum(float(np.exp(-cdist(rows, y, "sqeuclidean") / (2 * sigma2)).sum())
                   for rows in np.array_split(x, max(1, len(x) // 256)))

    aa = (kernel_sum(a, a) - len(a)) / (len(a) * (len(a) - 1))
    bb = (kernel_sum(b, b) - len(b)) / (len(b) * (len(b) - 1))
    ab = kernel_sum(a, b) / (len(a) * len(b))
    return aa + bb - 2 * ab


def request_stats(values, fields):
    idx = {name: i for i, name in enumerate(fields)}
    write = np.rint(values[:, idx["opcode"]]).astype(bool)
    sizes = values[:, idx["size"]]
    stats = {"records": len(values), "write_fraction": float(write.mean()),
            "size_mean_bytes": float(sizes.mean()), "size_q50_q95_q99_bytes": np.quantile(sizes, [.5,.95,.99]).tolist(),
            "read_bytes": float(sizes[~write].sum()), "write_bytes": float(sizes[write].sum())}
    if "timestamp" in idx:
        times = values[:, idx["timestamp"]]
        stats.update(duration_seconds=float(times.max() - times.min()),
                     timestamp_decreases_before_sort=int((np.diff(times) < 0).sum()))
    return stats


def adjacent_arrivals(rows, indices, timestamp, *, drop_backward=False):
    gaps = np.diff(rows[:, timestamp])
    adjacent = np.diff(indices) == 1
    backward = int(np.count_nonzero(adjacent & (gaps < 0)))
    if backward and not drop_backward:
        raise ValueError("arrival evaluation requires time-sorted adjacent requests")
    adjacent &= gaps >= 0
    selected = gaps[adjacent]
    if not len(selected):
        raise ValueError("arrival evaluation requires at least one nonnegative adjacent gap")
    arrivals = rows[1:][adjacent].copy()
    arrivals[:, timestamp] = np.log1p(1e6 * selected)
    return arrivals, backward


def evaluate(args):
    record = json.loads((args.run / "result.json").read_text())
    cfg = SimpleNamespace(**record["config"])
    cfg.split = getattr(cfg, "split", "chronological")
    common_fields = args.common_fields
    omit_response = bool(common_fields and "response" not in common_fields)
    source_records = args.reference_records or cfg.records
    if source_records < cfg.records or args.reference_records == cfg.records:
        raise ValueError("the separate reference must extend past the training prefix")
    manifest = getattr(cfg, "sampling_manifest", None)
    reference_start = getattr(args, "reference_start_record", None)
    if reference_start is None:
        reference_start = cfg.records
    if args.reference_records and not cfg.records <= reference_start < source_records:
        raise ValueError("the separate reference needs a nonempty interval after the training prefix")
    use_sampled_fit = bool(args.reference_records and manifest)
    if use_sampled_fit:
        layout = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if reference_start < layout["development_end_record"]:
            raise ValueError("the reference must start after the sampled development interval")
        fit, fields, fit_ids = read_trace(Path(cfg.input), cfg.schema, cfg.records,
                                         omit_response=omit_response)
        train, _ = split_trace(fit, cfg)
        raw, _, reference_ids = read_trace(args.input, cfg.schema, source_records,
                                            omit_response=omit_response)
        canonical = fit_ids + [value for value in reference_ids if value not in fit_ids]
        valid = align_volume_codes(raw[reference_start:], fields, reference_ids, canonical)
    else:
        raw, fields, _ = read_trace(args.input, cfg.schema, source_records,
                                    omit_response=omit_response)
        train, valid = split_trace(raw[:cfg.records], cfg)
    reference_scope = "held-out windows within the fitted source prefix"
    if args.reference_records:
        if not use_sampled_fit:
            valid = raw[reference_start:]
        reference_scope = f"source records {reference_start + 1} through {source_records}"
    with np.load(args.run / "trace.npz", allow_pickle=False) as arr:
        generated = arr["generated"]
        generated_fields = arr["fields"].tolist()
    first_generated = reference_start if args.reference_records else 0
    if args.arrival_intervals or getattr(args, "reference_start_record", None) is not None:
        if len(generated) < source_records:
            raise ValueError("not enough generated records for the separate reference")
        gen_time = generated_fields.index("timestamp")
        generated = generated[:source_records]
        generated = generated[np.argsort(generated[:, gen_time], kind="stable")][first_generated:]
    if args.arrival_intervals:
        real_time = fields.index("timestamp")
        fitted_indices, validation_indices = split_trace(source_indices(cfg.records, manifest), cfg)
        fitted_indices = fitted_indices[:, 0]
        validation_indices = validation_indices[:, 0]
        if args.reference_records:
            validation_indices = np.arange(first_generated, source_records)
        drop_backward = getattr(args, "drop_backward_arrivals", False)
        train, backward_train = adjacent_arrivals(train, fitted_indices, real_time, drop_backward=drop_backward)
        valid, backward_valid = adjacent_arrivals(valid, validation_indices, real_time, drop_backward=drop_backward)
        interval = [first_generated + 1, source_records]
        interval_span = float(np.ptp(generated[:, gen_time]))
        generated, _ = adjacent_arrivals(generated, np.arange(len(generated)), gen_time)
        fields = tuple("log_iat_us" if name == "timestamp" else name for name in fields)
        generated_fields = ["log_iat_us" if name == "timestamp" else name for name in generated_fields]
        if common_fields:
            common_fields = ["log_iat_us" if name == "timestamp" else name for name in common_fields]
    if common_fields:
        selected = [fields.index(name) for name in common_fields]
        train, valid = train[:, selected], valid[:, selected]
        generated = generated[:, [generated_fields.index(name) for name in common_fields]]
        fields = common_fields
    elif list(fields) != generated_fields:
        raise ValueError("evaluate differing schemas with --common-fields")
    op = fields.index("opcode")
    codec = TraceCodec(train, op, "minmax")
    normalized_real = codec.encode(valid)
    rng = np.random.default_rng(args.seed)
    n = min(args.eval_rows, len(valid)//2, len(generated))
    if n < 4:
        raise ValueError("need at least four rows per comparison")
    trials = []
    for _ in range(args.repeats):
        rows = rng.choice(len(valid), n * 2, replace=False)
        a, c = np.split(normalized_real[rows], 2)
        sample = generated[rng.choice(len(generated), n, replace=False)].copy()
        sample[:, op] = np.rint(sample[:, op])
        b = codec.encode(sample)
        bandwidth = max(float(np.median(np.square(a[1:] - a[:-1]).sum(axis=1))), 1e-12)
        trials.append({"real_generated_rbf_mmd2_u": rbf_mmd2(a, b, bandwidth),
                       "real_real_rbf_mmd2_u": rbf_mmd2(a, c, bandwidth),
                       "real_generated_linear_time_mmd2": mmd(a, b, rng, n),
                       "field_wasserstein_minmax": [float(wasserstein_distance(a[:, j], b[:, j]))
                                                    for j in range(len(fields))]})
    quad = np.asarray([test["real_generated_rbf_mmd2_u"] for test in trials])
    real = request_stats(valid, fields)
    fake = request_stats(generated, fields)
    result = {"scope": "validation reference versus generator; train-fitted minmax, fixed real-only RBF bandwidth per repeat",
              "reference_scope": reference_scope, "reference_source": str(args.input),
              "config": record["config"], "fields": fields,
              "validation": real, "generated": fake,
              "write_fraction_abs_error_pp": abs(real["write_fraction"] - fake["write_fraction"]) * 100,
              "mmd2_mean": float(quad.mean()), "mmd_mean": float(np.sqrt(quad.clip(min=0)).mean()),
              "mmd2_repeat_range": [float(quad.min()), float(quad.max())],
              "seed": args.seed, "sample_rows_per_side": n, "trials": trials}
    if args.arrival_intervals:
        result["time_feature"] = "log1p of inter-arrival microseconds on adjacent requests within a split"
        result["generated_record_interval_1based"] = interval
        result["generated_interval_span_seconds"] = interval_span
        if drop_backward:
            result["backward_arrivals_dropped"] = {"train": backward_train, "validation": backward_valid}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("write_fraction_abs_error_pp", "mmd2_mean", "mmd_mean",
                                            "mmd2_repeat_range")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--eval-rows", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--common-fields", nargs="+", help="Explicit common fields for a baseline comparison")
    parser.add_argument("--reference-records", type=int, help="Compare to a source file's suffix after the training prefix")
    parser.add_argument("--reference-start-record", type=int,
                        help="Skip this many source and generated rows in the separate reference")
    parser.add_argument("--arrival-intervals", action="store_true",
                        help="Score log arrival gaps over equal-length prefixes, excluding gaps across the split.")
    parser.add_argument("--drop-backward-arrivals", action="store_true",
                        help="Exclude and count negative gaps in the source's recorded order.")
    args = parser.parse_args()
    if args.repeats <= 0 or (args.common_fields and not {"opcode", "size"}.issubset(args.common_fields)):
        parser.error("use at least one repeat and include opcode and size in common fields")
    if args.reference_start_record is not None and args.reference_records is None:
        parser.error("--reference-start-record requires --reference-records")
    if args.drop_backward_arrivals and not args.arrival_intervals:
        parser.error("--drop-backward-arrivals requires --arrival-intervals")
    evaluate(args)
