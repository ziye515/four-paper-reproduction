"""Summarize completed PPGAN attribution experiments from their saved results."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
import sys

from run_ppgan_parallel import publish, read_json


TERMINAL_REPLAYS = {"done", "empty", "failed"}
TERMINAL_TRAINING = {"done", "failed", "pruned"}


def usable(row):
    return (row.get("state") == "done" and row.get("hit_pct") is not None
            and row.get("completed", 0) >= .999 * row["issued"])


def results(root):
    status = read_json(root / "status.json", {})
    replays = read_json(root / "replays.json", {})
    scores = read_json(root / "scores.json", {})
    training = status.get("training", [])
    real, warm, decode, train = [], [], [], []
    for key, row in replays.items():
        if not usable(row):
            continue
        if key.startswith("real/"):
            real.append(dict(key=key, volume=row["volume"], issued=row["issued"], completed=row["completed"],
                             hit_pct=row["hit_pct"], paper_pct=row["paper_hit_pct"],
                             p99_ms=row["p99_ms"], write_pct=row["write_request_pct"],
                             utc=datetime.fromtimestamp(row["start_utc"], timezone.utc).isoformat()))
        if key.endswith("/warm"):
            cold = replays.get(key.replace("/warm", "/cold"), {})
            if usable(cold):
                warm.append(dict(key=key, warm_pct=row["hit_pct"], cold_pct=cold["hit_pct"],
                                 difference_pp=row["hit_pct"] - cold["hit_pct"],
                                 cold_p99_ms=cold["p99_ms"], warm_p99_ms=row["p99_ms"],
                                 warmup=row["prefix_requests"]))
        if key.startswith("decode/") and not key.endswith("/model-order"):
            base = replays.get(key.rsplit("/", 1)[0] + "/model-order", {})
            if usable(base):
                decode.append(dict(key=key, hit_pct=row["hit_pct"], model_pct=base["hit_pct"],
                                   model_difference_pp=base["hit_pct"] - row["hit_pct"],
                                   p99_ms=row["p99_ms"], model_p99_ms=base["p99_ms"]))
    for case in training:
        reference = f'sparse-192-s{case["seed"]}'
        if case["id"] == reference:
            continue
        baseline = {row["day"]: row for row in scores.get(reference, []) if usable(row)}
        for row in scores.get(case["id"], []):
            other = baseline.get(row["day"])
            if not usable(row) or not other:
                continue
            train.append(dict(case=case["id"], reference=reference, day=row["day"],
                              hit_difference_pp=row["hit_pct"] - other["hit_pct"],
                              positive_write_ks_difference=(row["positive_write_ks"] - other["positive_write_ks"]
                                  if row.get("positive_write_ks") is not None
                                  and other.get("positive_write_ks") is not None else None),
                              p99_ms=row["p99_ms"], hit_pct=row["hit_pct"]))
    decode_groups = defaultdict(list)
    for row in decode:
        decode_groups[row["key"].rsplit("/", 1)[-1]].append(row["model_difference_pp"])
    return dict(
        status_time=status.get("time"),
        complete=(bool(replays and training) and status.get("cpu_exit") == 0
                  and all(r.get("state") in TERMINAL_REPLAYS for r in replays.values())
                  and all(r.get("state") in TERMINAL_TRAINING for r in training)
                  and all(r["id"] in scores for r in training if r["state"] == "done")),
        real=real, warm=warm, decode=decode, training_pairs=train,
        decode_means={key: dict(n=len(values), mean_model_difference_pp=mean(values))
                      for key, values in decode_groups.items()},
        invalid_replays={key: row for key, row in replays.items() if row["state"] in TERMINAL_REPLAYS and not usable(row)},
        training_exits={row["id"]: row["state"] for row in training})


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    publish(directory / "summary.json", results(directory))
