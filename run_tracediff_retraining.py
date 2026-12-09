"""Train successive TraceDiff configurations until each workload passes its held-out test."""
import argparse
from itertools import count
from pathlib import Path
import shutil
import subprocess
import time

from run_tracediff_progressive import DEFAULT_CONFIG, PROJECT, UPSTREAM, dump_json, read_json, score, sha256, train


def candidates(full_checkpoint, half_checkpoint, max_windows, seed):
    if full_checkpoint is None:
        yield "reference-fresh", None, "train_idx.txt", min(1536, max_windows), 200, seed, 0.0
    else:
        yield "restart-increased-windows", None, "train_idx.txt", min(3072, max_windows), 100, seed + 1, 0.0
    for windows in (3072, 6144, 12288):
        if windows <= max_windows:
            for mode, checkpoint, index in (
                ("full", full_checkpoint, "train_idx.txt"),
                ("half", half_checkpoint, None),
            ):
                if checkpoint is not None:
                    yield f"{mode}-continue-{windows}", checkpoint, index, windows, 220, seed, 0.0
    # The reference script visits every window in an epoch. Try that schedule
    # on the same data after the sampled-window stages.
    if full_checkpoint is not None and max_windows > 12288:
        yield "full-uncapped", full_checkpoint, "train_idx.txt", 0, 202, seed, 0.0
    # Restart from independent initializations. Train both the reference objective
    # and the denoised-state classification variant on the same validation segments.
    budget = min(6144, max_windows)
    for replica in count(1):
        for weight in (0.0, 0.5):
            variant = "reference" if weight == 0 else "denoised-class-loss"
            yield f"restart-{replica:03}-{variant}", None, "train_idx.txt", budget, 100, seed + replica, weight


def check_space(output, host_volume):
    # The WSL ext4 disk is sparse. The host must be able to grow it.
    for path in {output, host_volume}:
        if shutil.disk_usage(path).free < 3 * 1024**3:
            raise OSError(f"less than 3 GiB available on {path}; training paused")


def retry(action, label):
    for attempt in range(2):
        try:
            return action()
        except subprocess.CalledProcessError as error:
            print(f"{label}: attempt {attempt + 1} returned {error.returncode}; see stage log", flush=True)
            if attempt == 0:
                time.sleep(20)
    return None


def accepted_on_test(directory, checkpoint, data, config, target):
    validation = retry(
        lambda: score(directory / "validation", checkpoint, data, config, target, "validation", 6),
        f"{directory.name} validation",
    )
    if validation is None:
        return {"status": "validation_failed"}
    if validation["pass_count"] < len(target):
        return {"status": "validation_below_target", "validation": validation}
    testing = retry(lambda: score(directory / "test", checkpoint, data, config, target, "test", 0),
                    f"{directory.name} test")
    state = "test_failed" if testing is None else (
        "numeric_pass" if testing["pass_count"] == len(target) else "test_below_target"
    )
    return {"status": state, "validation": validation, "test": testing}


def run(args):
    original = args.original.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(DEFAULT_CONFIG)
    paper = read_json(PROJECT / "configs" / "paper_targets.json")["tracediff"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip()
    if commit != config["upstream_commit"]:
        raise ValueError(f"unexpected TraceDiff commit: {commit}")
    state_path = output / "retraining.json"
    state = read_json(state_path) if state_path.exists() else {}
    active = {}
    for workload in args.workload:
        folder = original / workload
        data = (args.data_override.resolve(strict=True) if args.data_override else
                (args.data_root / workload / "data").resolve(strict=True))
        label = args.label or workload
        index = data / "train_idx.txt"
        count_sections = sum(bool(row.strip()) for row in index.read_text().splitlines())
        max_windows = count_sections * (config["train"]["segment_size"] - config["train"]["context_len"])
        if max_windows == 0:
            raise ValueError(f"empty training split: {index}")
        full = folder / "epoch-200/train/final_model.pth"
        half = folder / "reduced-epoch-200/train/final_model.pth"
        half_index = folder / "reduced-inputs/train_idx_half.txt"
        if args.data_override:
            full = half = None
        else:
            full_status = folder / "epoch-200/train.status"
            half_status = folder / "reduced-epoch-200/train.status"
            if not (full.is_file() and full_status.is_file() and full_status.read_text().strip() == "0"):
                raise FileNotFoundError(f"200-epoch training has not completed for {workload}: {full}")
            half = half if (half.is_file() and half_index.is_file() and half_status.is_file()
                            and half_status.read_text().strip() == "0") else None
        target = [list(row) for row in zip(paper["ordered_metric_names"], paper["directions"],
                                           paper[workload], strict=True)]
        trials = state.setdefault(label, {})
        protocol = {"data": str(data), "splits": {split: sha256(data / f"{split}_idx.txt")
                                                   for split in ("train", "val", "test")},
                    "target": target, "commit": commit, "config": config,
                    "accepted_scale": {"iat": "seconds", "address": "512-byte sectors", "acf_lags": 40}}
        protocol_path = output / label / "protocol.json"
        protocol_path.parent.mkdir(parents=True, exist_ok=True)
        if protocol_path.exists() and read_json(protocol_path) != protocol:
            raise ValueError(f"retraining protocol changed: {protocol_path}")
        dump_json(protocol_path, protocol)
        if full is not None:
            for existing in sorted(folder.glob("*/test/acceptance.json")):
                report = read_json(existing)
                if (report["pass_count"] == len(target)
                        and report["split_sha256"] == protocol["splits"]["test"]):
                    trials[existing.parent.parent.name] = {"status": "numeric_pass", "test": report}
                    dump_json(state_path, state)
                    break
        if any(item["status"] == "numeric_pass" for item in trials.values()):
            continue
        active[label] = (data, target, half_index, candidates(full, half, max_windows,
                                                              config["train"]["random_seed"]))

    while active:
        for label, (data, target, half_index, trials) in list(active.items()):
            journal = state[label]
            for name, resume, index, windows, epoch, seed, weight in trials:
                if name not in journal:
                    break
            check_space(output, args.host_volume)
            directory = output / label / name
            directory.mkdir(parents=True, exist_ok=True)
            train_config = dict(config["train"], train_windows_per_epoch=windows,
                                random_seed=seed, sampled_class_weight=weight)
            actual_index = index or str(half_index)
            # A checkpoint saved at the end of the 200-epoch cosine schedule
            # has already reached its minimum learning rate.
            horizon = 300 if resume is not None else epoch
            budget = f"{windows:,}" if windows else "all"
            print(f"{label}/{name}: {budget} windows per epoch, target epoch {epoch}", flush=True)
            checkpoint = retry(lambda: train(directory, data, train_config, epoch, resume,
                                             actual_index, schedule_epochs=horizon,
                                             save_every=20 if windows else 1),
                               f"{label}/{name} training")
            result = {"status": "train_failed"} if checkpoint is None else accepted_on_test(
                directory, checkpoint, data, config["generate"], target)
            journal[name] = {**result, "train_windows_per_epoch": windows,
                             "target_epoch": epoch, "schedule_epochs": horizon, "training_seed": seed,
                             "initialized_from": str(resume) if resume else None,
                             "training_split_sha256": sha256(data / actual_index),
                             "sampled_class_weight": weight}
            dump_json(state_path, state)
            print(f"{label}/{name}: {result['status']}", flush=True)
            if result["status"] == "numeric_pass":
                del active[label]
            elif name.endswith(("-reference", "-denoised-class-loss")) and all(
                journal.get(trial, {}).get("status") == "train_failed"
                for trial in (
                    name.replace("denoised-class-loss", "reference"),
                    name.replace("reference", "denoised-class-loss"),
                )
            ):
                raise RuntimeError(f"{label}: both restart variants failed to run; inspect stage logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload", choices=read_json(DEFAULT_CONFIG)["workloads"], action="append")
    parser.add_argument("--host-volume", type=Path, default=Path("/mnt/c"))
    parser.add_argument("--data-override", type=Path)
    parser.add_argument("--label")
    args = parser.parse_args()
    args.workload = args.workload or ["prxy_0", "hm_0", "src1_2"]
    if (args.data_override or args.label) and (len(args.workload) != 1 or not args.label):
        parser.error("an alternative data root requires one workload and an explicit label")
    run(args)
