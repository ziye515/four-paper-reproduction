"""Extend the 24-epoch TraceDiff runs and compare fixed validation rollouts."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

from run_matrix import dump_json


PROJECT = Path(__file__).resolve().parent
UPSTREAM = PROJECT / "external" / "TraceDiff"
DEFAULT_CONFIG = PROJECT / "configs" / "tracediff_author_longer.json"
EVALUATOR = PROJECT / "src" / "tracediff_evaluate.py"
STAGES = (50, 100, 200)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def command(directory, name, module_or_script, options):
    argv = [sys.executable, "-B", *module_or_script]
    for option, value in options.items():
        argv.extend((f"--{option}", str(value)))
    log_path = directory / f"{name}.log"
    if log_path.exists():
        attempt = 1
        while (directory / f"{name}-attempt-{attempt}.log").exists():
            attempt += 1
        log_path.rename(directory / f"{name}-attempt-{attempt}.log")
    dump_json(directory / f"{name}-command.json", {"argv": argv, "cwd": str(UPSTREAM)})
    with log_path.open("xb") as log:
        done = subprocess.run(argv, cwd=UPSTREAM, stdout=log, stderr=subprocess.STDOUT)
    (directory / f"{name}.status").write_text(f"{done.returncode}\n")
    done.check_returncode()


def train(directory, data, config, epoch, resume=None, train_index="train_idx.txt", *,
          schedule_epochs=None, save_every=10):
    output = directory / "train" / "final_model.pth"
    status = directory / "train.status"
    if output.is_file() and status.is_file() and status.read_text().strip() == "0":
        return output
    directory.mkdir(parents=True, exist_ok=True)
    options = {**config, "data_root": data, "save_dir": output.parent, "train_idx": train_index,
               "epochs": epoch, "schedule_epochs": schedule_epochs or STAGES[-1],
               "save_every_n_epochs": save_every}
    if resume:
        options["resume"] = resume
    saved = [(int(path.stem.rsplit("_", 1)[1]), path)
             for path in output.parent.glob("checkpoint_epoch_*.pth")]
    if restart := max((item for item in saved if item[0] < epoch - 1), default=None):
        options["resume"] = restart[1]
    dump_json(directory / "train-input.json", {
        "start_checkpoint": str(resume) if resume else None,
        "start_checkpoint_sha256": sha256(resume) if resume else None,
        "retry_checkpoint": str(options["resume"]) if options.get("resume") != resume else None,
        "train_split_sha256": sha256(data / train_index),
    })
    command(directory, "train", ["-m", "Trace.DiffusionModels.train_structured_diffusion"], options)
    if not output.is_file():
        raise FileNotFoundError(output)
    return output


def score(directory, checkpoint, data, config, target, split, case_count):
    directory.mkdir(parents=True, exist_ok=True)
    name = "val_idx.txt" if split == "validation" else "test_idx.txt"
    output = directory / "generate"
    if not (output / "summary.json").is_file():
        options = {**config, "data_root": data, "test_idx": name, "save_dir": output,
                   "resume": checkpoint, "use_all_test_cases": int(case_count == 0),
                   "num_test_cases": case_count}
        command(directory, "generate", ["-m", "Trace.DiffusionModels.generate_structured_diffusion"], options)
    report = read_json(output / "summary.json")
    expected_cases = len((data / name).read_text().splitlines())
    if case_count:
        expected_cases = min(case_count, expected_cases)
    if report["config"]["test_idx"] != name or len(report["cases"]) != expected_cases:
        raise ValueError(f"incorrect split or case count in {output}")
    if Path(report["config"]["resume"]) != checkpoint:
        raise ValueError(f"unexpected checkpoint in {output}")
    for label, time_unit, address_unit in (("seconds-sectors", "seconds", "sectors512"),
                                          ("ticks-bytes", "ticks", "bytes")):
        result = directory / f"metrics-{label}.json"
        if not result.is_file():
            command(directory, f"evaluate-{label}", [str(EVALUATOR), str(data), str(output)],
                    {"iat-unit": time_unit, "address-unit": address_unit,
                     "output": result, "index": name})
    metric_report = read_json(directory / "metrics-seconds-sectors.json")
    if [row["test_index"] for row in metric_report["cases"]] != report["selected_indices"]:
        raise ValueError(f"unexpected evaluation case order in {output}")
    if any(row["context"] != config["context_len"] or row["events"] != config["gen_length"]
           for row in metric_report["cases"]):
        raise ValueError(f"unexpected context or rollout length in {output}")
    checks = {}
    shortfall = 0.0
    for metric, direction, threshold in target:
        stats = metric_report["aggregate"][metric]
        mean = stats["mean"]
        difference = mean - threshold if direction == "lower" else threshold - mean
        checks[metric] = {**stats, "target": threshold, "direction": direction, "pass": difference <= 0}
        shortfall += math.log1p(max(0.0, difference) / threshold)
    result = {"split": split, "split_sha256": sha256(data / name),
              "scoring": {"iat": "seconds", "address": "512-byte sectors", "acf_lags": metric_report["acf_lags"]},
              "cases": report["selected_indices"], "checkpoint": str(checkpoint),
              "checkpoint_sha256": sha256(checkpoint), "metrics": checks,
              "pass_count": sum(metric["pass"] for metric in checks.values()), "shortfall": shortfall}
    dump_json(directory / "acceptance.json", result)
    print(f"{directory.parent.name}/{split}: {result['pass_count']}/8, shortfall {shortfall:.4f}", flush=True)
    return result


def reduced_split(data, directory, seed):
    strata = defaultdict(list)
    for row in (data / "train_idx.txt").read_text().splitlines():
        strata[tuple(row.split()[1:])].append(row)
    sampler = random.Random(seed)
    selected = []
    for rows in strata.values():
        selected.extend(sampler.sample(rows, (len(rows) + 1) // 2))
    index = directory / "train_idx_half.txt"
    index.parent.mkdir(parents=True, exist_ok=True)
    expected = "\n".join(sorted(selected)) + "\n"
    if index.exists() and index.read_text() != expected:
        raise ValueError(f"reduced training split changed: {index}")
    index.write_text(expected)
    return index


def best_candidate(candidates):
    return min(candidates, key=lambda key: (-candidates[key]["pass_count"], candidates[key]["shortfall"]))


def run(args):
    config = read_json(DEFAULT_CONFIG)
    targets = read_json(PROJECT / "configs" / "paper_targets.json")["tracediff"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip()
    if commit != config["upstream_commit"]:
        raise ValueError(f"unexpected TraceDiff commit: {commit}")
    os.environ.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    campaign_path = args.output / "campaign.json"
    protocol_path = args.output / "protocol.json"
    protocol = {"upstream_commit": commit, "stages": [24, *STAGES], "config": config,
                "validation_case_count": args.validation_cases, "targets": targets,
                "reduced_split": "fixed stratified half of training segments",
                "selection": "most validation thresholds passed, then smallest sum of log relative shortfalls",
                "acceptance_scope": "numeric thresholds under local scoring; paper splits and units unconfirmed"}
    args.output.mkdir(parents=True, exist_ok=True)
    if protocol_path.is_file() and read_json(protocol_path) != protocol:
        raise ValueError("existing campaign uses a different protocol")
    dump_json(protocol_path, protocol)
    campaign = read_json(campaign_path) if campaign_path.is_file() else {}
    for workload in args.workload:
        folder = args.output / workload
        original = args.original / workload
        data = (original / "data").resolve(strict=True)
        baseline = original / "full-context" / "train" / "final_model.pth"
        target = list(zip(targets["ordered_metric_names"], targets["directions"], targets[workload], strict=True))
        entry = campaign.setdefault(workload, {"candidates": {}})
        candidates = entry["candidates"]
        checkpoint = baseline
        for epoch in (24, *STAGES):
            directory = folder / f"epoch-{epoch:03}"
            if epoch > 24:
                checkpoint = train(directory, data, config["train"], epoch, checkpoint)
            candidates[directory.name] = score(directory / "validation", checkpoint, data,
                                               config["generate"], target, "validation", args.validation_cases)
            dump_json(campaign_path, campaign)
        full_candidates = {key: result for key, result in candidates.items() if key.startswith("epoch-")}
        full_best = best_candidate(full_candidates)
        run_reduced = full_candidates[full_best]["pass_count"] < len(target)
        if not run_reduced:
            full_test = score(folder / full_best / "test", Path(candidates[full_best]["checkpoint"]), data,
                              config["generate"], target, "test", 0)
            entry["full_test"] = full_test
            run_reduced = full_test["pass_count"] < len(target)
            dump_json(campaign_path, campaign)
        if run_reduced:
            index = reduced_split(data, folder / "reduced-inputs", config["train"]["random_seed"])
            checkpoint = None
            for epoch in STAGES:
                directory = folder / f"reduced-epoch-{epoch:03}"
                checkpoint = train(directory, data, config["train"], epoch, checkpoint, index)
                candidates[directory.name] = score(directory / "validation", checkpoint, data,
                                                   config["generate"], target, "validation", args.validation_cases)
                dump_json(campaign_path, campaign)
        best = best_candidate(candidates)
        validation = candidates[best]
        testing = score(folder / best / "test", Path(validation["checkpoint"]), data,
                        config["generate"], target, "test", 0)
        entry.update(selected=best, test=testing, numeric_pass=testing["pass_count"] == len(target))
        dump_json(campaign_path, campaign)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=lambda path: Path(path).resolve())
    parser.add_argument("output", type=lambda path: Path(path).resolve())
    parser.add_argument("--workload", action="append", choices=read_json(DEFAULT_CONFIG)["workloads"])
    parser.add_argument("--validation-cases", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.validation_cases < 0:
        parser.error("--validation-cases must be nonnegative. Zero evaluates all validation segments.")
    arguments.workload = arguments.workload or ["prxy_0", "hm_0", "src1_2"]
    run(arguments)
