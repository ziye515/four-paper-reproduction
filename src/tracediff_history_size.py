"""Compare a train-fitted size decoder on observed histories and free rollouts."""
import argparse
from collections import Counter, defaultdict, deque
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tracediff_evaluate import evaluate


DEPTH = 3


def listed_segments(data, split):
    records = (data / f"{split}_idx.txt").read_text().splitlines()
    return [line.split()[0] for line in records]


def events(rows):
    return [(int(op), int(size)) for op, size in rows[:, [1, 3]]]


def fit(data, filenames):
    counts = defaultdict(Counter)
    inputs = {}
    for name in filenames:
        path = data / name
        inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        history = deque(maxlen=DEPTH)
        for token in events(np.loadtxt(path, delimiter=",", dtype=np.int64)):
            context = tuple(history)
            for length in range(len(context) + 1):
                counts[context[len(context) - length:]][token] += 1
            history.append(token)
    return counts, inputs


def prediction(counts, history, next_op, rng=None):
    context = tuple(history)
    for depth in range(len(context), -1, -1):
        candidates = counts.get(context[len(context) - depth:], {})
        if next_op is not None:
            candidates = {token: count for token, count in candidates.items() if token[0] == next_op}
        if sum(candidates.values()) >= (8 if depth else 1):
            break
    if not candidates:
        candidates = counts[()]
    if rng is None:
        # Marginalize over the unknown next operation when using observed history.
        sizes = Counter()
        for (_, size), count in candidates.items():
            sizes[size] += count
        return sizes.most_common(1)[0][0]
    tokens = list(candidates)
    weights = np.asarray(list(candidates.values()), dtype=float)
    return tokens[rng.choice(len(tokens), p=weights / weights.sum())][1]


def run(args):
    splits = {split: listed_segments(args.data, split) for split in ("train", "val", "test")}
    if sum(map(len, splits.values())) != len(set().union(*map(set, splits.values()))):
        raise ValueError("expected distinct segments across all splits")
    counts, inputs = fit(args.data, splits["train"])
    manifest = json.loads((args.generation / "summary.json").read_text())
    if manifest.get("config", {}).get("observed_history"):
        raise ValueError("free-rollout inputs are required")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    observed_cases = []
    for case in manifest["cases"]:
        index = case["test_index"]
        source = (args.generation / case["metrics_file"]).parent
        real_path, = source.glob("real_tail_*.csv")
        fake_path, = source.glob("generated_*.csv")
        raw = np.loadtxt(args.data / splits["test"][index], delimiter=",", dtype=np.int64)
        real = np.loadtxt(real_path, delimiter=",", dtype=np.int64, skiprows=1)
        with fake_path.open(newline="") as stream:
            rows = csv.reader(stream)
            header = next(rows)
            fake = list(rows)
        context_end = len(raw) - len(real)
        if context_end < DEPTH or len(real) != len(fake) or not np.array_equal(real, raw[context_end:]):
            raise ValueError(f"misaligned held-out case: {source}")
        context = events(raw[:context_end])
        observed = deque(context[-DEPTH:], maxlen=DEPTH)
        rollout = observed.copy()
        observed_sizes = []
        rng = np.random.default_rng([args.seed, index])
        for row, actual in zip(fake, events(real)):
            observed_sizes.append((prediction(counts, observed, None), observed[-1][1]))
            observed.append(actual)
            operation = int(row[1])
            size = prediction(counts, rollout, operation, rng)
            row[3] = str(size)
            row[4] = str(int(row[2]) + size)
            rollout.append((operation, size))
        observed_sizes = np.asarray(observed_sizes)
        observed_cases.append({"test_index": index, "events": len(real),
            "train_fitted_accuracy": float(np.mean(observed_sizes[:, 0] == real[:, 3])),
            "previous_size_accuracy": float(np.mean(observed_sizes[:, 1] == real[:, 3]))})
        dest = output / source.name
        dest.mkdir()
        (dest / real_path.name).write_bytes(real_path.read_bytes())
        with (dest / fake_path.name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(fake)
    manifest["method"] = "TraceDiff free rollout with a train-fitted discrete size decoder"
    (output / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    observed = {"cases": observed_cases,
                "aggregate": {field: float(np.mean([row[field] for row in observed_cases]))
                              for field in ("train_fitted_accuracy", "previous_size_accuracy")},
                "fitted_segments_sha256": inputs, "seed": args.seed, "context_events": DEPTH}
    (output / "observed-size.json").write_text(json.dumps(observed, indent=2) + "\n")
    metrics_path = output / "paper-metrics-seconds-sectors.json"
    evaluate(args.data, output, 40, "seconds", "sectors512", metrics_path)
    scored = json.loads(metrics_path.read_text())
    for case, result in zip(manifest["cases"], scored["cases"], strict=True):
        if case["test_index"] != result["test_index"]:
            raise ValueError("rollout metric ordering changed")
        (output / case["metrics_file"]).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(observed["aggregate"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("generation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261205)
    run(parser.parse_args())
