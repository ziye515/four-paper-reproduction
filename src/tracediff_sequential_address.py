"""Test training-fitted contiguous address decoding on existing TraceDiff rollouts."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from tracediff_evaluate import evaluate


def fit(data, train_index):
    trials = Counter()
    sequential = Counter()
    hashes = {}
    for line in (data / train_index).read_text().splitlines():
        name = line.split()[0]
        path = data / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        address, size = np.loadtxt(path, delimiter=",", dtype=np.int64, usecols=(2, 3)).T
        prior_sizes = size[:-1]
        contiguous = np.diff(address) == prior_sizes
        trials.update(prior_sizes.tolist())
        sequential.update(prior_sizes[contiguous].tolist())
    probabilities = {size: sequential[size] / count for size, count in trials.items()}
    return probabilities, sum(sequential.values()) / sum(trials.values()), hashes


def run(data, generation, output, train_index, seed):
    manifest = json.loads((generation / "summary.json").read_text())
    if manifest["config"].get("observed_history"):
        raise ValueError("free rollouts are required")
    split = manifest["config"]["test_idx"]
    fit_files = {row.split()[0] for row in (data / train_index).read_text().splitlines()}
    held_out = {row.split()[0] for row in (data / split).read_text().splitlines()}
    if fit_files & held_out:
        raise ValueError("address calibration overlaps the evaluation split")
    probabilities, default, hashes = fit(data, train_index)
    output.mkdir(parents=True, exist_ok=False)
    for case in manifest["cases"]:
        name = Path(case["metrics_file"]).parent.name
        source = generation / name
        dest = output / name
        dest.mkdir()
        real, = source.glob("real_tail_*.csv")
        generated, = source.glob("generated_*.csv")
        shutil.copyfile(real, dest / real.name)
        with generated.open(newline="") as stream:
            rows = csv.reader(stream)
            header = next(rows)
            requests = list(rows)
        rng = np.random.default_rng([seed, case["test_index"]])
        for previous, request in zip(requests, requests[1:]):
            size = int(previous[3])
            if rng.random() < probabilities.get(size, default):
                request[2] = str(int(previous[2]) + size)
                request[4] = str(int(request[2]) + int(request[3]))
        with (dest / generated.name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(requests)
        for key, value in (("case_dir", dest), ("generated_file", dest / generated.name), ("real_file", dest / real.name),
                           ("metrics_file", dest / "metrics.json")):
            case[key] = str(value)
    manifest["method"] = "TraceDiff free rollout with contiguous-address adjustment fitted to training segments"
    (output / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "address-calibration.json").write_text(json.dumps(
        {"seed": seed, "probability_by_previous_size": probabilities, "fallback_probability": default,
         "training_segments_sha256": hashes}, indent=2) + "\n")
    result = evaluate(data, output, 40, "seconds", "sectors512",
                      output / "paper-metrics-seconds-sectors.json", split)
    for case, metrics in zip(manifest["cases"], result["cases"], strict=True):
        Path(case["metrics_file"]).write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("generation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-index", default="train_idx.txt")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    run(args.data, args.generation, args.output, args.train_index, args.seed)
