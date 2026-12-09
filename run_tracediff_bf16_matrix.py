"""Run the four 105-epoch prxy_0 BF16 trials and select DDIM on validation."""

import argparse
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from run_tracediff_progressive import DEFAULT_CONFIG, PROJECT, UPSTREAM, command, dump_json, read_json, score, sha256


GROUPS = {"A": (2, 6), "B": (4, 6), "C": (2, 12), "D": (4, 12)}
STEPS = (20, 50, 100)
EPOCHS = 105
PAUSED = 75
POLL_SECONDS = 5
LOW_FREE = 896
RESUME_FREE = 1792
STABLE_SAMPLES = 3
OOM = re.compile(rb"CUDA out of memory|torch\.(?:cuda\.)?OutOfMemoryError|cudaErrorMemoryAllocation", re.I)


def gpu_sample():
    output = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=10,
    )
    return dict(zip(("free_mib", "used_mib", "total_mib", "utilization_pct"),
                    (int(value.strip()) for value in output.strip().split(",")), strict=True))


def checkpoint_files(directory):
    return sorted((directory / "train").glob("checkpoint_epoch_*.pth"),
                  key=lambda path: int(path.stem.rsplit("_", 1)[1]))


def finished_epochs(directory):
    files = checkpoint_files(directory)
    return int(files[-1].stem.rsplit("_", 1)[1]) + 1 if files else 0


def launch_training(folder, options):
    if shutil.disk_usage(folder.parent).free < 3 * 1024**3:
        raise OSError(f"less than 3 GiB free on {folder.parent}")
    folder.mkdir(parents=True, exist_ok=True)
    pause = folder / "pause-request"
    pause.unlink(missing_ok=True)
    options = dict(options, save_dir=folder / "train", pause_file=pause)
    files = checkpoint_files(folder)
    if files:
        options["resume"] = files[-1]
    attempt = max((int(path.stem.rsplit("-", 1)[1]) for path in folder.glob("train-attempt-*.log")), default=0) + 1
    log = folder / f"train-attempt-{attempt}.log"
    argv = [sys.executable, "-Bu", "-m", "Trace.DiffusionModels.train_structured_diffusion"]
    for key, value in options.items():
        argv.extend((f"--{key}", str(value)))
    dump_json(log.with_suffix(".json"), {"argv": argv, "cwd": str(UPSTREAM)})
    with log.open("xb") as stream:
        process = subprocess.Popen(argv, cwd=UPSTREAM, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    return process, log


def finish_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return


def train_all(output, base_options, state, parallel, *, trials=None, epochs=EPOCHS, keep_epochs=()):
    trials = trials or {name: dict(history_layers=history, dit_depth=depth)
                        for name, (history, depth) in GROUPS.items()}
    pending = []
    running = {}
    for name in trials:
        folder = output / name
        if finished_epochs(folder) < epochs:
            pending.append(name)
        else:
            state["training"][name]["status"] = "complete"
        state["training"][name]["epochs"] = finished_epochs(folder)
    capacity = parallel
    high_samples = STABLE_SAMPLES
    low_samples = 0
    sensor_failures = 0
    retry_after = 0.0
    oom_retries = dict.fromkeys(trials, 0)
    try:
        while pending or running:
            for name, (process, log) in list(running.items()):
                folder = output / name
                info = state["training"][name]
                files = checkpoint_files(folder)
                # The newest checkpoint has already been atomically published by the trainer.
                for obsolete in files[:-2]:
                    if int(obsolete.stem.rsplit("_", 1)[1]) + 1 not in keep_epochs:
                        obsolete.unlink(missing_ok=True)
                info["epochs"] = finished_epochs(folder)
                code = process.poll()
                if code is None:
                    continue
                del running[name]
                finish_process_group(process)
                if info["epochs"] == epochs and code in (0, PAUSED):
                    info["status"] = "complete"
                    print(f"{name}: finished {epochs} epochs", flush=True)
                elif code == PAUSED:
                    pending.append(name)
                    info["status"] = "paused"
                    print(f"{name}: checkpointed and paused at {info['epochs']} epochs", flush=True)
                else:
                    with log.open("rb") as stream:
                        stream.seek(max(0, log.stat().st_size - 65536))
                        was_oom = OOM.search(stream.read()) is not None
                    if not was_oom or oom_retries[name] >= 3:
                        info["status"] = "failed"
                        raise RuntimeError(f"{name} returned {code}; see {log}")
                    oom_retries[name] += 1
                    capacity = max(1, min(capacity - 1, len(running)))
                    retry_after = time.monotonic() + 30
                    pending.append(name)
                    info["status"] = "oom_waiting"
                    info["oom_retries"] = oom_retries[name]
                    print(f"{name}: CUDA OOM at {info['epochs']} saved epochs; concurrency now {capacity}", flush=True)

            try:
                sample = gpu_sample()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                sensor_failures += 1
                if sensor_failures in (1, 6):
                    print(f"GPU monitor temporarily unavailable: {error}", flush=True)
                high_samples = low_samples = 0
                time.sleep(POLL_SECONDS)
                continue
            sensor_failures = 0
            state["gpu"] = sample
            ram = next(int(line.split()[1]) // 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                       if line.startswith("MemAvailable:"))
            state["available_ram_mib"] = ram
            state["peak_used_mib"] = max(state.get("peak_used_mib", 0), sample["used_mib"])
            state["concurrency_limit"] = capacity
            low_samples = low_samples + 1 if sample["free_mib"] < LOW_FREE or ram < 900 else 0
            high_samples = high_samples + 1 if sample["free_mib"] >= RESUME_FREE and ram >= 1500 else 0
            pause_in_flight = any(state["training"][name]["status"] == "pausing" for name in running)
            if low_samples >= STABLE_SAMPLES and running and not pause_in_flight:
                # D, then C/B/A, in fixed order so GPU pressure cannot select based on the score.
                name = max(running)
                (output / name / "pause-request").touch()
                state["training"][name]["status"] = "pausing"
                retry_after = time.monotonic() + 30
                high_samples = 0
                print(f"{name}: pause at next checkpoint; GPU free {sample['free_mib']} MiB, RAM available {ram} MiB", flush=True)
            elif high_samples >= STABLE_SAMPLES and not pause_in_flight and time.monotonic() >= retry_after:
                # Check again shortly after starting a process so its CUDA allocations are visible.
                if pending and len(running) < capacity:
                    name = pending.pop(0)
                    running[name] = launch_training(output / name, dict(base_options, **trials[name]))
                    process, log = running[name]
                    state["training"][name].update(status="running", pid=process.pid, log=str(log))
                    print(f"{name}: pid {process.pid}, starting at {finished_epochs(output / name)} of {epochs} epochs", flush=True)
            publish_status(output, state)
            if pending or running:
                time.sleep(POLL_SECONDS)
    finally:
        for process, _ in running.values():
            finish_process_group(process)
        for process, _ in running.values():
            process.wait(timeout=30)


def publish_status(output, state):
    state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    dump_json(output / "status.json", state)


def compare(result, aggregate=None):
    metrics = result["metrics"]
    counts = {"strict": 0, "within_5pct": 0, "within_10pct": 0}
    shortfall = 0.0
    for key, metric in metrics.items():
        mean = aggregate[key]["mean"] if aggregate is not None else metric["mean"]
        target = metric["target"]
        if not math.isfinite(mean):
            raise ValueError(f"non-finite score for {key}")
        change = (mean - target) / target
        gap = change if metric["direction"] == "lower" else -change
        for label, tolerance in zip(counts, (0, 0.05, 0.10), strict=True):
            counts[label] += gap <= tolerance + 1e-12
        shortfall += math.log1p(max(0, gap))
    return {**counts, "shortfall": shortfall}


def evaluate(directory, checkpoint, data, config, target, split, case_count=None):
    if case_count is None:
        case_count = 6 if split == "validation" else 0
    result = score(directory, checkpoint, data, config, target, split, case_count)
    generation = read_json(directory / "generate/summary.json")
    options = generation["config"]
    if options["sample_steps"] != config["sample_steps"] or options["sampler"] != "ddim":
        raise ValueError(f"incorrect DDIM configuration in {directory}")
    adjusted = directory / "sequential-address"
    adjusted_report = adjusted / "paper-metrics-seconds-sectors.json"
    if not adjusted_report.is_file():
        if adjusted.exists():
            adjusted.rename(adjusted.with_name(f"sequential-address-incomplete-{time.time_ns()}"))
        command(directory, "sequential-address", [str(PROJECT / "src/tracediff_sequential_address.py"),
                                                   str(data), str(directory / "generate"), str(adjusted)], {})
    aggregate = read_json(adjusted_report)["aggregate"]
    seconds = sum(read_json(directory / "generate" / case["metrics_file"])["runtime"]["generation_seconds"]
                  for case in generation["cases"])
    return {**compare(result), "generation_seconds": seconds, "cases": result["cases"],
            "checkpoint_sha256": result["checkpoint_sha256"], "acceptance": str(directory / "acceptance.json"),
            "sequential_address": {**compare(result, aggregate), "report": str(adjusted_report)}}


def run(args):
    output = args.output.resolve()
    data = args.data.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(DEFAULT_CONFIG)
    paper = read_json(PROJECT / "configs/paper_targets.json")["tracediff"]
    target = [list(row) for row in zip(paper["ordered_metric_names"], paper["directions"], paper["prxy_0"], strict=True)]
    options = dict(config["train"], data_root=str(data), amp=1, amp_dtype="bf16",
                   epoch_sampling_seed=config["train"]["random_seed"], epochs=EPOCHS,
                   schedule_epochs=EPOCHS, save_every_n_epochs=1)
    protocol = {"data": str(data), "split_hashes": {split: sha256(data / f"{split}_idx.txt") for split in ("train", "val", "test")},
                "groups": {name: list(layers) for name, layers in GROUPS.items()}, "train": options,
                "generation": dict(config["generate"], ddim_eta=0), "ddim_steps": list(STEPS), "targets": target,
                "selection": ["10% pass count", "5% pass count", "sum of log relative shortfalls", "generation seconds"],
                "selection_split": "validation only; preselected winner evaluated on all independent test segments"}
    if (output / "protocol.json").is_file() and read_json(output / "protocol.json") != protocol:
        raise ValueError("output directory already contains a different protocol")
    dump_json(output / "protocol.json", protocol)
    state = {"phase": "training", "training": {name: {"status": "waiting", "epochs": 0} for name in GROUPS}, "validation_completed": 0}
    publish_status(output, state)
    try:
        train_all(output, options, state, args.parallel)
        state["phase"] = "validation"
        candidates = {}
        for name in GROUPS:
            checkpoint = checkpoint_files(output / name)[-1]
            for steps in STEPS:
                key = f"{name}-ddim-{steps}"
                state["evaluating"] = key
                publish_status(output, state)
                directory = output / name / f"ddim-{steps}" / "validation"
                result = evaluate(directory, checkpoint, data, dict(config["generate"], ddim_eta=0, sample_steps=steps), target, "validation")
                if candidates and result["cases"] != next(iter(candidates.values()))["cases"]:
                    raise ValueError("validation candidates used different segments")
                candidates[key] = {"group": name, "ddim_steps": steps, **result}
                dump_json(output / "validation.json", candidates)
                state["validation_completed"] = len(candidates)
        winner = min(candidates.values(), key=lambda row: (-row["within_10pct"], -row["within_5pct"],
                                                           row["shortfall"], row["generation_seconds"]))
        name, steps = winner["group"], winner["ddim_steps"]
        state.update(phase="independent_test", evaluating=f"{name}-ddim-{steps}")
        publish_status(output, state)
        directory = output / name / f"ddim-{steps}" / "test"
        checkpoint = checkpoint_files(output / name)[-1]
        test = evaluate(directory, checkpoint, data, dict(config["generate"], ddim_eta=0, sample_steps=steps), target, "test")
        report = {"winner": {"history_layers": GROUPS[name][0], "dit_depth": GROUPS[name][1], "epochs": EPOCHS,
                             "amp_dtype": "bf16", **winner}, "test": test, "validation": candidates}
        dump_json(output / "result.json", report)
        state.update(phase="complete", result=str(output / "result.json"))
        publish_status(output, state)
        print(f"Complete: {name} / {steps} DDIM steps, independent strict {test['strict']}/8, 5% {test['within_5pct']}/8, 10% {test['within_10pct']}/8", flush=True)
    except BaseException as error:
        state.update(phase="error", error=str(error))
        publish_status(output, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parallel", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        signal.signal(signal.SIGHUP, signal.default_int_handler)
        os.environ.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        run(args)
