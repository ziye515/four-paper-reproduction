"""Measure K5 volume-zero drift with matched chronological windows."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from accurate import TraceCodec, source_indices, split_trace
from accurate_evaluate import adjacent_arrivals, rbf_mmd2, request_stats
from accurate_trace import read_trace


FIELDS = ("log_iat_us", "opcode", "offset", "size")


def features(rows, indices, columns):
    arrivals, _ = adjacent_arrivals(rows, indices, columns[0])
    selected = arrivals[:, columns]
    selected[:, 1] = np.rint(selected[:, 1])
    return selected


def profile(rows, time, columns):
    selected = features(rows, np.arange(len(rows)), columns)
    offsets = selected[:, 2]
    result = request_stats(selected, FIELDS)
    result.update(
        time_span_seconds=float(np.ptp(rows[:, time])),
        interarrival_us_q50_q95_q99=np.expm1(np.quantile(selected[:, 0], [.5, .95, .99])).tolist(),
        unique_offsets=int(len(np.unique(offsets))),
        same_offset_fraction=float(np.mean(offsets[1:] == offsets[:-1])),
        consecutive_offset_fraction=float(np.mean(offsets[1:] == offsets[:-1] + selected[:-1, 3])),
    )
    return result, selected


def run(args):
    meta = json.loads((args.runs[0] / "result.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**meta["config"])
    fit, fields, volumes = read_trace(args.fit, "k5", cfg.records)
    raw, real_fields, real_volumes = read_trace(args.input, "k5", args.records)
    if fields != real_fields or len(volumes) != 1 or real_volumes != volumes:
        raise ValueError("use matching single-volume fit and reference inputs")
    columns = [fields.index(name) for name in ("timestamp", *FIELDS[1:])]
    layout = json.loads(args.manifest.read_text(encoding="utf-8"))
    development_end = layout["development_end_record"]
    indices = source_indices(cfg.records, args.manifest)
    if not np.array_equal(fit, raw[indices[:, 0]]) or args.records <= development_end:
        raise ValueError("sampled rows and manifest must match the reference development interval")
    fit_train, _ = split_trace(fit, cfg)
    train_indices, _ = split_trace(indices, cfg)
    training = features(fit_train, train_indices[:, 0], columns)
    codec = TraceCodec(training, FIELDS.index("opcode"), "minmax")
    rng = np.random.default_rng(args.seed)
    train = codec.encode(training)
    pairs = rng.integers(len(train), size=(4096, 2))
    bandwidth = max(float(np.median(np.square(train[pairs[:, 0]] - train[pairs[:, 1]]).sum(axis=1))), 1e-12)
    time = columns[0]
    traces = {}
    for directory in args.runs:
        with np.load(directory / "trace.npz", allow_pickle=False) as artifact:
            if tuple(artifact["fields"]) != fields or len(artifact["generated"]) < args.records:
                raise ValueError(f"incompatible generated trace in {directory}")
            values = artifact["generated"][:args.records]
            traces[str(directory)] = values[np.argsort(values[:, time], kind="stable")]

    masks = {"all": np.ones(len(FIELDS), dtype=bool)}
    masks.update({f"without_{name}": np.arange(len(FIELDS)) != i for i, name in enumerate(FIELDS)})
    blocks = []
    boundaries = sorted(set(range(0, args.records, args.block_rows)) | {development_end, args.records})
    for first, stop in zip(boundaries, boundaries[1:]):
        row = {"record_interval_1based": [first + 1, stop], "development": stop <= development_end}
        row["real"], real_data = profile(raw[first:stop], time, columns)
        n = min(args.eval_rows, len(real_data) // 2)
        if n < 4:
            raise ValueError(f"too few comparison rows in {first + 1}–{stop}")
        real = codec.encode(real_data)
        pairs = [rng.choice(len(real), n * 2, replace=False).reshape(2, n) for _ in range(args.repeats)]
        row["real_vs_real_mmd"] = float(np.mean([np.sqrt(max(0., rbf_mmd2(real[a], real[b], bandwidth)))
                                                 for a, b in pairs]))
        row["generated"] = {}
        for name, values in traces.items():
            stats, data = profile(values[first:stop], time, columns)
            generated = codec.encode(data)
            trials = [generated[rng.choice(len(generated), n, replace=False)] for _ in pairs]
            stats["mmd_by_fields"] = {
                label: float(np.mean([np.sqrt(max(0., rbf_mmd2(real[a][:, mask], trial[:, mask], bandwidth)))
                                      for (a, _), trial in zip(pairs, trials)]))
                for label, mask in masks.items()
            }
            row["generated"][name] = stats
        blocks.append(row)
    result = {"input": str(args.input), "sample_manifest": str(args.manifest), "fields": FIELDS,
              "development_end_record": development_end, "rbf_sigma_squared": bandwidth,
              "seed": args.seed, "eval_rows_per_side": args.eval_rows, "repeats": args.repeats,
              "blocks": blocks}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "fit", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--records", type=int, default=800000)
    parser.add_argument("--block-rows", type=int, default=100000)
    parser.add_argument("--eval-rows", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if min(args.records, args.block_rows, args.eval_rows) < 8 or args.repeats < 1:
        parser.error("use at least eight rows per block and one repeat")
    run(args)
