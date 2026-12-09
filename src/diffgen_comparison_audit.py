"""Recount the comparisons defined by the DiffGen fidelity and cache tables."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path


BASELINES = ("JEDI", "TraceRAR", "TRAGEN", "Transformer", "LSTM", "RNN")
DATASETS = ("baleen", "rocksdb", "systor")
FIELDS = ("Timestamp", "ID", "Size")
METRICS = ("MSE", "MAE", "ED", "MMD")
POLICIES = ("LRU", "FIFO", "LFU", "2Q", "LIRS", "TinyLFU")


def load(path, dimensions, metrics):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[column] for column in dimensions)
            if key in rows:
                raise ValueError(f"duplicate record {key} in {path}")
            rows[key] = row
    table = {}
    for key, row in rows.items():
        for metric in metrics:
            score = float(row[metric])
            if not math.isfinite(score):
                raise ValueError(f"nonfinite {metric} for {key} in {path}")
            table[(*key, metric)] = (score, row.get("input_compatibility_valid", "True") == "True")
    return table


def compare(table, contexts, metrics):
    result = {}
    for context in contexts:
        for method, metric in product(BASELINES, metrics):
            ours, valid_ours = table[(*context, "DiffGen", metric)]
            theirs, valid_theirs = table[(*context, method, metric)]
            status = ("incompatible_input" if not (valid_ours and valid_theirs) else
                      "tie" if ours == theirs else "win" if ours < theirs else "loss")
            result[(*context, method, metric)] = status
    return result


def summarize(results):
    counts = Counter(results.values())
    included = len(results) - counts["incompatible_input"]
    return {"possible": len(results), "valid": included,
            "wins": counts["win"], "ties": counts["tie"], "losses": counts["loss"],
            "incompatible_input": counts["incompatible_input"],
            "strict_win_fraction": counts["win"] / included if included else None}


def run(root, output):
    fidelity_path = root / "fidelity.csv"
    fidelity = load(fidelity_path, ("dataset", "field", "method"), METRICS)
    field_scores = compare(fidelity, product(DATASETS, FIELDS), METRICS)
    cache_path = root / "object-utility.csv"
    cache_metrics = tuple(f"reference_zscore_{metric}" for metric in METRICS)
    cache = load(cache_path, ("dataset", "policy", "quantity", "method"), cache_metrics)
    cache_scores = compare(cache, product(("baleen",), POLICIES, ("HR", "AL")), cache_metrics)
    data = {
        "scope": "Each strict win compares DiffGen to one published baseline for the same condition. "
                 "Local cache comparisons use fixed 4 KiB objects and reference-normalized metrics.",
        "fidelity": {"axes": [3, 3, 4, len(BASELINES)], "paper_claimed_wins": 240,
                     "paper_claimed_comparisons": 252, "local": summarize(field_scores),
                     "by_dataset": {dataset: summarize({k: v for k, v in field_scores.items() if k[0] == dataset})
                                    for dataset in DATASETS}},
        "baleen_cache": {"axes": [6, 2, 4, len(BASELINES)], "paper_claimed_wins": 300,
                         "paper_claimed_comparisons": 336, "local": summarize(cache_scores)},
        "sources": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (fidelity_path, cache_path)},
    }
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale_adapted", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.scale_adapted, args.output)
