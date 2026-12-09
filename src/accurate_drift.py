"""Measure chronological drift beyond a fitted LLGAN source prefix."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from accurate import TraceCodec, read_trace, split_trace
from accurate_evaluate import rbf_mmd2, request_stats


FIELDS = ("opcode", "offset", "size")
FIT_SETTINGS = ("schema", "records", "split", "train_fraction", "steps", "split_seed")


def summarize(rows, training_offsets):
    stats = request_stats(rows, FIELDS)
    offsets = rows[:, 1]
    stats["within_segment_repeat_offset_fraction"] = 1 - len(np.unique(offsets)) / len(offsets)
    stats["training_seen_offset_fraction"] = float(np.isin(offsets, training_offsets).mean())
    stats["consecutive_repeat_offset_fraction"] = float((offsets[1:] == offsets[:-1]).mean())
    return stats


def run(args):
    cfg = SimpleNamespace(**json.loads((args.runs[0] / "result.json").read_text())["config"])
    cfg.split = getattr(cfg, "split", "chronological")
    split_steps = getattr(cfg, "split_steps", 0)
    raw, fields, _ = read_trace(args.input, cfg.schema, args.records)
    raw = raw[:, [fields.index(name) for name in FIELDS]]
    train, valid = split_trace(raw[:cfg.records], cfg)
    future_start = args.after_record or cfg.records
    if future_start < cfg.records or min(len(valid) // 2, len(train), (args.records - future_start) // 2) < args.sample_rows:
        raise ValueError("insufficient training, held-out or post-prefix records for the requested samples")
    training_offsets = np.unique(train[:, 1])
    codec = TraceCodec(train, 0, "minmax")
    training = codec.encode(train)
    rng = np.random.default_rng(args.seed)
    pairs = rng.integers(len(train), size=(4 * args.sample_rows, 2))
    sigma2 = max(float(np.median(np.square(training[pairs[:, 0]] - training[pairs[:, 1]]).sum(axis=1))), 1e-12)
    references = []
    for directory in args.runs:
        run_config = json.loads((directory / "result.json").read_text())["config"]
        run_config.setdefault("split", "chronological")
        settings = FIT_SETTINGS if not split_steps else tuple(key for key in FIT_SETTINGS if key != "steps")
        if (run_config.get("split_steps", 0) != split_steps
                or any(run_config.get(key) != getattr(cfg, key, None) for key in settings)):
            raise ValueError(f"incompatible fitted split in {directory}")
        with np.load(directory / "trace.npz", allow_pickle=False) as trace:
            generated_fields = trace["fields"].tolist()
            generated = trace["generated"][:, [generated_fields.index(name) for name in FIELDS]]
        generated[:, 0] = np.rint(generated[:, 0])
        if len(generated) < args.sample_rows:
            raise ValueError(f"insufficient generated records in {directory}")
        references.append((str(directory), codec.encode(generated), summarize(generated, training_offsets)))
    train_trials = [training[rng.choice(len(training), args.sample_rows, replace=False)] for _ in range(args.repeats)]
    generated_trials = {name: [values[rng.choice(len(values), args.sample_rows, replace=False)]
                               for _ in range(args.repeats)] for name, values, _ in references}

    def compare(rows, label, start=None, stop=None):
        tests = []
        normalized = codec.encode(rows)
        for repeat in range(args.repeats):
            samples = normalized[rng.choice(len(rows), args.sample_rows * 2, replace=False)]
            sampled, real_control = np.split(samples, 2)
            test = {"real_vs_real": rbf_mmd2(sampled, real_control, sigma2),
                    "real_vs_train": rbf_mmd2(sampled, train_trials[repeat], sigma2)}
            test.update({name: rbf_mmd2(sampled, trials[repeat], sigma2)
                         for name, trials in generated_trials.items()})
            tests.append(test)
        mmd = {name: float(np.sqrt(max(0, np.mean([trial[name] for trial in tests])))) for name in tests[0]}
        return {"segment": label, "first_record_inclusive_1based": start, "last_record_inclusive_1based": stop,
                "statistics": summarize(rows, training_offsets), "mmd": mmd, "mmd2_trials": tests}

    result = {"input": str(args.input), "fields": FIELDS, "fit_config": vars(cfg),
              "seed": args.seed, "sample_rows_per_side": args.sample_rows,
              "block_rows": args.block_rows, "training_rbf_sigma_squared": sigma2,
              "minmax_training_bounds": [codec.lo.tolist(), codec.hi.tolist()],
              "training_statistics": summarize(train, training_offsets),
              "generated_statistics": {name: stats for name, _, stats in references}, "post_prefix_blocks": []}
    if args.after_record:
        result.update(evaluate_after_record=future_start,
                      scaling_reference="first run size from the original source prefix")
    else:
        result["prefix_holdout"] = compare(valid, "in-prefix holdout")
    for start in range(future_start, len(raw), args.block_rows):
        stop = min(len(raw), start + args.block_rows)
        if stop - start < 2 * args.sample_rows:
            result["post_prefix_blocks"].append({"first_record_inclusive_1based": start + 1,
                                                 "last_record_inclusive_1based": stop,
                                                 "statistics": summarize(raw[start:stop], training_offsets),
                                                 "mmd": None})
            continue
        result["post_prefix_blocks"].append(compare(raw[start:stop], "post-prefix", start + 1, stop))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"training_rbf_sigma_squared": sigma2, "blocks": len(result["post_prefix_blocks"]),
                      "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=int, required=True)
    parser.add_argument("--block-rows", type=int, default=60000)
    parser.add_argument("--after-record", type=int,
                        help="Only score later records, with scaling still fitted on the original prefix.")
    parser.add_argument("--sample-rows", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if args.sample_rows < 2 or args.repeats < 1 or args.block_rows < 2 * args.sample_rows or args.output.exists():
        parser.error("sample rows, block rows and repeat count must permit disjoint samples, and output must be new")
    run(args)
