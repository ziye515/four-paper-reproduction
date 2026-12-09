"""Execute the PPGAN parameter matrix and publish progress for the local dashboard."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import os
import subprocess
import sys
import time

if sys.platform != "win32":
    import fcntl


# A full-capacity replay was measured at 6.3 GiB RSS before its Python wrapper.
REPLAY_START_RAM_MIB = 7500
TRAIN_START_RAM_MIB = 3000
EARLY_STAGE_START_RAM_MIB = 2700
REPLAY_STARTUP_SECONDS = 30
OVERLAP_RAM_MARGIN_MIB = 600
SPLIT_CRITIC_ALLOCATOR_MIB = 3300
SPLIT_CRITIC_STAGE_MIB = 3450
FULL_WDEV_CONTROL_ID = "wdev_0-long-direct-uniform-test"


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError as exc:
            # Windows readers can briefly forbid renaming a file while it is open.
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def gpu_sample():
    try:
        query = "name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw"
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            text=True, timeout=5).splitlines()[0]
        name, total, used, free, util, temp, power = [part.strip() for part in line.split(",")]
        return dict(time=time.time(), name=name, total=int(total), used=int(used),
                    free=int(free), utilization=int(util), temperature=int(temp) if temp.isdigit() else None,
                    watts=float(power) if power.replace(".", "", 1).isdigit() else None)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def experiment_matrix(inputs, prior):
    data = {v: inputs / f"{v}.csv.gz" for v in ("hm_0", "wdev_0", "usr_0", "proj_0")}
    data["wdev_2"] = prior / "ppgan-extra-volumes/wdev_2.csv.gz"
    data["hm_1"] = prior / "ppgan-extra-volumes/hm_1.csv.gz"
    for v in ("10029", "10039"):
        data[v] = prior / f"ppgan-tencent/downloads/tencent-{v}.npz"
    variants = [
        ("baseline", {}),
        ("long", {"steps": 512}),
        ("lower-lr", {"lr": 0.0005}),
        ("sqrt-hist", {"sqrt_hist": True}),
        ("stronger-count", {"moment_weight": 4}),
        ("relu-count", {"head": "relu"}),
        ("start-address", {"cover": False}),
        ("temporal-locality", {"locality_weight": 4}),
    ]
    options = [(v, label, params) for (label, params), v in
               itertools.product(variants, ("hm_0", "wdev_0"))]
    options[4:4] = [(v, "baseline", {}) for v in
                    ("usr_0", "proj_0", "wdev_2", "10029", "10039", "hm_1")]
    options.extend(("wdev_0", f"locality-{weight}", {"locality_weight": weight})
                   for weight in (0.25, 1.0))
    options.extend(("wdev_0", f"count4-locality-{weight}",
                    {"moment_weight": 4, "locality_weight": weight})
                   for weight in (0.5, 1.0))
    cropped = inputs / "wdev_0-first-16384MB.npz"
    if cropped.is_file():
        grid = {"input": str(cropped), "chunk_bytes": 8_000_000}
        options.extend((("wdev_0", "8mb-grid", grid),
                        ("wdev_0", "8mb-grid-locality-1.0", grid | {"locality_weight": 1.0}),
                        ("wdev_0", "8mb-grid-count4", grid | {"moment_weight": 4}),
                        ("wdev_0", "8mb-grid-support1", grid | {"address_support_weight": 1}),
                        ("wdev_0", "8mb-grid-support4", grid | {"address_support_weight": 4}),
                        ("wdev_0", "8mb-grid-adversarial", grid | {"moment_weight": 0}),
                        ("wdev_0", "8mb-grid-keep-histogram", grid | {"carry_histogram_critic": True}),
                        ("wdev_0", "8mb-grid-keep-histogram-lr5e4",
                         grid | {"carry_histogram_critic": True, "lr": 0.0005}),
                        ("wdev_0", "8mb-grid-keep-histogram-sqrt",
                         grid | {"carry_histogram_critic": True, "sqrt_hist": True}),
                        ("wdev_0", "8mb-grid-keep-histogram-seed2718",
                         grid | {"carry_histogram_critic": True, "seed": 2718}),
                        ("wdev_0", "8mb-grid-keep-histogram-tanh-bce",
                         grid | {"carry_histogram_critic": True, "histogram_tanh_probability": True}),
                        ("wdev_0", "8mb-grid-keep-histogram-count4",
                         grid | {"carry_histogram_critic": True, "moment_weight": 4}),
                        ("wdev_0", "8mb-grid-reset-histogram-tanh-bce",
                         grid | {"histogram_tanh_probability": True}),
                        ("wdev_0", "8mb-grid-reset-histogram-tanh-bce-adversarial",
                         grid | {"histogram_tanh_probability": True, "moment_weight": 0}),
                        ("wdev_0", "8mb-grid-sigmoid", grid | {"head": "sigmoid"})))
        options.extend(("wdev_0", f"8mb-grid-address-profile-{weight}",
                        grid | {"address_profile_weight": weight, "histogram_tanh_probability": True})
                       for weight in (0.25, 1.0))
    options.extend(("wdev_0", f"count4-locality-1.0-seed{seed}",
                    {"moment_weight": 4, "locality_weight": 1., "seed": seed})
                   for seed in (2718, 31415))
    return [dict(id=f"{volume}-{label}", volume=volume, variant=label, input=str(data[volume]),
                 steps=192, head="sparse", lr=0.001, seed=1729, moment_weight=2, cover=True,
                 sqrt_hist=False, batch=4, fade=64, microbatch=1, state="queued")
            | params for volume, label, params in options]


def train_argv(source, root, case, resume, stage, allocator_mib, split_critic=False):
    argv = [sys.executable, "-Bu", str(source / "ppgan.py"), "--input", case["input"],
            "--output", str(root / "training" / case["id"]), "--amp", "--fixed-holdout",
            "--samples", "4", "--checkpoint-every", "8", "--threads", "2",
            "--head", case["head"], "--steps-per-stage", str(case["steps"]),
            "--fade-steps", str(case["fade"]), "--lr", str(case["lr"]),
            "--seed", str(case["seed"]), "--batch", str(case["batch"]),
            "--gp-microbatch", str(case["microbatch"]), "--moment-weight", str(case["moment_weight"]),
            "--cover" if case["cover"] else "--no-cover", "--stop-after-stage", str(stage),
            "--allocator-mib", str(allocator_mib), "--trim-cpu-heap",
            "--grid-cache", str(root / "grid-cache"),
            "--yield-file", str(root / "logs" / f'{case["id"]}.yield')]
    chunk_bytes = case.get("chunk_bytes", 8 * 2**20 if case["volume"] == "hm_0" else 0)
    if chunk_bytes:
        argv.extend(["--chunk-bytes", str(chunk_bytes)])
    if case.get("address_profile_weight"):
        argv.extend(["--address-profile-weight", str(case["address_profile_weight"])])
    argv.append("--stop-collapsed")
    if case["sqrt_hist"]:
        argv.append("--histogram-sqrt-mass")
    if case.get("histogram_tanh_probability"):
        argv.append("--histogram-tanh-probability")
    if case.get("locality_weight"):
        argv.extend(["--locality-weight", str(case["locality_weight"])])
    if case.get("address_support_weight"):
        argv.extend(["--address-support-weight", str(case["address_support_weight"])])
    if case.get("carry_histogram_critic"):
        argv.append("--carry-histogram-critic")
    if split_critic:
        argv.append("--split-critic-backward")
    if resume:
        argv.append("--resume")
    return argv


def execute(argv, log):
    with log.open("ab") as output:
        subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, check=True)


def score(root, source, case, prior):
    out = root / "scores" / case["id"]
    existing = read_json(out / "metrics.json")
    if existing is not None:
        return existing

    import numpy as np
    from ppgan_evaluate import distances, parts, summary
    from ppgan_sist import sist

    run = root / "training" / case["id"]
    out.mkdir(parents=True, exist_ok=True)
    references = {}
    baseline = prior / "ppgan-calibrated"
    group = "hm_0" if case["volume"] == "hm_1" else "wdev_0" if case["volume"] == "wdev_2" else case["volume"]
    for other in ("hm_0", "wdev_0", "proj_0", "usr_0"):
        if other != group:
            with np.load(baseline / other / "samples.npz", allow_pickle=False) as data:
                references[other] = data["generated_counts"][:2, 1]
    calibrated = out / "calibrated"
    if not (calibrated / "result.json").is_file():
        execute([sys.executable, str(source / "ppgan_calibrate.py"), "--run", str(run),
                 "--input", case["input"], "--output", str(calibrated)], out / "evaluate.log")
    reports = {}
    for label, directory in (("direct", run), ("calibrated", calibrated)):
        rf = out / f"rf-{label}.json"
        if not rf.is_file():
            execute([sys.executable, str(source / "ppgan_heat.py"), "--run", str(directory),
                     "--input", case["input"], "--output", str(rf), "--evaluation-half", "development"],
                    out / "evaluate.log")
        rf_report = read_json(rf)["reports"]
        with np.load(directory / "samples.npz", allow_pickle=False) as data:
            real, fake = (data[key][:2] for key in ("heldout_counts", "generated_counts"))
        real_stats, fake_stats = summary(real), summary(fake)
        rng = np.random.default_rng(1204)
        ks = distances(real[:, 1], fake[:, 1], rng, positive_only=True)["ks_log_counts"]
        reference_ks = distances(real[:1, 1], real[1:, 1], rng, positive_only=True)["ks_log_counts"]
        reference_sist = sist(real[0, 1], real[1, 1])
        own = parts(real[:, 1], fake[:, 1])["mean"] / reference_sist
        others = {key: parts(real[:, 1], array)["mean"] / reference_sist for key, array in references.items()}
        actual, generated = real_stats["write_fraction"], fake_stats["write_fraction"]
        gap = None if actual is None or generated is None else abs(actual - generated) * 100
        rf_real, rf_generated = (rf_report[key]["active_hit_rate"] for key in ("real", "mixed"))
        reports[label] = dict(write_real=actual, write_generated=generated, write_gap=gap,
                              ks=ks, ks_reference=reference_ks, sist=own, sist_others=others,
                              sist_closest=all(abs(1 - own) <= abs(1 - value) for value in others.values()),
                              heat_real=rf_real, heat_generated=rf_generated)
    publish(out / "metrics.json", reports)
    return reports


def rank(metrics):
    gap = metrics["write_gap"] if metrics["write_gap"] is not None else 100
    ks = metrics["ks"] if metrics["ks"] is not None else 1
    heat_gap = abs(metrics["heat_real"] - metrics["heat_generated"])
    checks = (gap <= 3, ks <= (metrics["ks_reference"] or 0), metrics["sist_closest"], heat_gap <= .01)
    return -sum(checks), gap / 3 + ks / max(metrics["ks_reference"] or 0, .02) + heat_gap / .01


def replay(root, source, simulator, job):
    case, variant, profile, split = job
    name = f'{case["id"]}-{variant}-{profile}-{split}'
    run = root / "training" / case["id"] if variant == "direct" else root / "scores" / case["id"] / "calibrated"
    out = root / "replays" / name
    args = [sys.executable, str(source / "ppgan_mqsim.py"), "--run", str(run), "--input", case["input"],
            "--mqsim", str(simulator), "--output", str(out), "--address-profile", profile,
            "--samples", "2", "--sample-offset", "2" if split == "test" else "0",
            "--minimum-completion-fraction", "0.999", "--timeout", "480", "--reuse-finished"]
    uniform = root / "replays" / f'{case["id"]}-{variant}-uniform-{split}'
    uniform_result = read_json(uniform / "result.json", {})
    real_windows = uniform_result.get("results", [])
    if profile != "uniform" and len(real_windows) == 2:
        binary_hash = hashlib.sha256((simulator / "MQSim").read_bytes()).hexdigest()
        if all(row["real"].get("simulator_binary_sha256") == binary_hash for row in real_windows):
            args.extend(["--real-replays", str(uniform)])
    if not (out / "result.json").is_file():
        execute(args, root / "replays" / f"{name}.log")
    return replay_metrics(out)


def replay_metrics(path):
    complete = read_json(path / "result.json", {})
    real_replays = complete.get("real_replays")
    results = {}
    for window in sorted(path.glob("window-*")):
        for side in ("real", "generated"):
            base = Path(real_replays) / window.name if side == "real" and real_replays else window
            result = read_json(base / side / "result.json")
            if result:
                fields = ("write_hit_ratio", "write_hits", "tested_write_pages", "completion_fraction",
                          "device_response_time_us_p50_p90_p99", "accepted")
                results.setdefault(window.name, {})[side] = {key: result[key] for key in fields}
    return results


def log_tail(path):
    try:
        with path.open("rb") as fp:
            fp.seek(max(0, fp.seek(0, 2) - 4300))
            return "\n".join(fp.read().decode(errors="replace").splitlines()[-5:])
    except OSError:
        return ""


def stage_budget(progress, steps):
    stage = 0 if not progress else progress["stage"] + (progress["step"] >= steps)
    # The early stages share one process to avoid rereading the input at each resolution.
    boundary = min(6, max(4, stage))
    return boundary, {4: 400, 5: 1200, 6: 3810}[boundary]


def use_split_critic(case, stage):
    supported = (
        case["volume"] == "wdev_0"
        and (case["variant"] in ("locality-0.25", "locality-1.0")
             or case["variant"].startswith(("count4-locality-", "8mb-grid")))
        or case["volume"] == "hm_0" and case["variant"] == "stronger-count" and case["seed"] != 1729
    )
    return stage == 6 and supported and not case.get("solo") and not case.get("disable_split")


def split_allocator(case):
    if case["variant"].startswith("8mb-grid-reset-histogram"):
        # Same grid and heads previously peaked at 2796-2868 MiB on this GPU.
        return 3020
    return SPLIT_CRITIC_ALLOCATOR_MIB


def available_ram():
    if sys.platform == "win32":
        import psutil
        return psutil.virtual_memory().available // 2**20
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def packing_workers(queued, active, sample, headroom, ram, ceiling, background):
    """Identify workers that can yield to admit the highest-priority stage."""
    if not queued or not active or not sample:
        return []
    _, _, stage, need, _ = queued[0]
    if stage == 4 or (ram >= TRAIN_START_RAM_MIB and need + headroom <= sample["free"]):
        return []
    workers = [case for _, _, case in active.values()]
    lighter = [case for case in workers if case["scheduled_stage"] < stage]
    surviving_budget = background + sum(case["reserved_mib"] for case in workers
                                        if case["scheduled_stage"] >= stage)
    if surviving_budget + need > ceiling:
        return []
    releasable = sum(case["reserved_mib"] for case in lighter)
    # Allow for the CUDA context released with each worker. The actual launch
    # still requires freshly sampled free memory after the workers exit.
    if sample["free"] + releasable + 200 * len(lighter) < need + headroom:
        return []
    return lighter


def main(root, jobs, headroom, simulator=None, replay_start_ram=REPLAY_START_RAM_MIB):
    prior, source = root.parent, root / "source"
    simulator = simulator or prior / "deps/MQSim-linear-fill"
    for name in ("training", "logs", "scores", "replays"):
        (root / name).mkdir(exist_ok=True)
    lock = (root / "scheduler.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, str(source))
    cases = experiment_matrix(root / "inputs", prior)
    active, scores, running_replay = {}, {}, None
    pending_replays, replay_rows = deque(), {}
    full_wdev_control_queued = False
    full_wdev_control_pending = (
        (root / "training" / "wdev_0-long" / "result.json").is_file()
        and not (root / "replays" / FULL_WDEV_CONTROL_ID / "result.json").is_file())
    samples = deque(read_json(root / "gpu.json", [])[-1800:], maxlen=1800)
    for v in ("hm_0", "wdev_0"):
        label = f"probe-{v}"
        probe = read_json(root / label / "result.json")
        if probe:
            row = dict(id=label, volume=v, steps=16, variant="concurrency-probe", state="probe-complete",
                       batch=4, microbatch=1, lr=.001, moment_weight=2, head="sparse", seed=1729)
            cases.append(row)
    for case in cases:
        if case["state"] == "probe-complete":
            continue
        if not Path(case["input"]).is_file():
            case.update(state="failed", error="missing input")
    targets = read_json(source / "paper_targets.json")["ppgan"]
    volumes = ("hm_0", "wdev_0", "usr_0", "proj_0", "wdev_2", "hm_1", "10029", "10039")
    selected_volumes = set()
    queued_confirmations = set()
    score_pool = ThreadPoolExecutor(max_workers=1)
    replay_pool = ThreadPoolExecutor(max_workers=1)
    background = 65
    started_at = 0
    packing_target = None
    packing_attempts = {}
    while True:
        sample = gpu_sample()
        if sample:
            samples.append(sample)
            if not active and sample["used"] < 500:
                background = max(65, sample["used"])
        ram = available_ram()
        for key, (process, log, case) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del active[key]
            train_dir = root / "training" / key
            case.pop("pid", None)
            case.pop("reserved_mib", None)
            case.pop("allocator_mib", None)
            split_critic = case.pop("split_critic", False)
            case.pop("yielding", None)
            stopped = read_json(train_dir / "pruned.json")
            if code == 0 and stopped:
                case.update(state="pruned", error=stopped["reason"])
            elif code == 0 and read_json(train_dir / "result.json"):
                case["state"] = "scoring"
                scores[key] = score_pool.submit(score, root, source, case, prior)
            elif code == 0 and (train_dir / "stage.latest.pt").is_file():
                case["state"] = "queued"
            else:
                tail = log_tail(root / "logs" / f"{key}.log")
                oom = "out of memory" in tail.lower()
                cuda_failed = "cuda error: unknown error" in tail.lower()
                can_retry = not train_dir.exists() or (train_dir / "stage.latest.pt").is_file()
                if (oom or cuda_failed or code == -9) and can_retry and not case.get("retried"):
                    case.update(state="queued", retried=True, solo=oom and code != -9,
                                disable_split=oom and split_critic,
                                error="训练进程异常退出，等待从检查点重试")
                else:
                    case.update(state="failed", error=tail or f"exit {code}")
        for key, future in list(scores.items()):
            if not future.done():
                continue
            case = next(row for row in cases if row["id"] == key)
            try:
                case.update(state="scored", metrics=future.result())
            except Exception as exc:
                case.update(state="score-failed", error=str(exc) + "\n" + log_tail(
                    root / "scores" / key / "evaluate.log"))
            del scores[key]
        for volume in volumes:
            if volume in selected_volumes:
                continue
            group = [c for c in cases if c["volume"] == volume and c["variant"] != "concurrency-probe"]
            if any(c["state"] in ("queued", "training", "scoring") for c in group):
                continue
            selected_volumes.add(volume)
            candidates = [(c, variant) for c in group for variant in c.get("metrics", {})]
            if not candidates:
                continue
            case, variant = min(candidates, key=lambda pair: rank(pair[0]["metrics"][pair[1]]))
            case["selected"] = variant
            if volume in ("hm_0", "wdev_0"):
                for seed in (2718, 31415):
                    extra = {key: value for key, value in case.items()
                             if key not in ("metrics", "error", "selected", "solo", "retried")}
                    extra.update(id=f'{case["id"]}-seed{seed}', seed=seed, state="queued",
                                 confirmation_variant=variant)
                    cases.append(extra)
            if (case["id"], variant) != ("wdev_0-long", "direct"):
                for profile in ("uniform", "train-joint-slots"):
                    pending_replays.append((case, variant, profile, "test"))
        if not full_wdev_control_queued:
            long_wdev = next(case for case in cases if case["id"] == "wdev_0-long")
            if long_wdev["state"] == "scored":
                pending_replays.appendleft((long_wdev, "direct", "train-joint-slots", "test"))
                pending_replays.appendleft((long_wdev, "direct", "uniform", "test"))
                full_wdev_control_queued = True
            elif long_wdev["state"] in ("failed", "score-failed"):
                full_wdev_control_pending = False
        for case in cases:
            key = case["id"]
            if case.get("confirmation_variant") and case["state"] == "scored" and key not in queued_confirmations:
                pending_replays.append((case, case["confirmation_variant"], "train-joint-slots", "test"))
                queued_confirmations.add(key)
        if running_replay and running_replay[1].done():
            row, future = running_replay
            try:
                row.update(state="complete", results=future.result())
            except Exception as exc:
                row.update(state="failed", error=str(exc) + "\n" +
                           log_tail(root / "replays" / f'{row["id"]}.log'))
            if row["id"] == FULL_WDEV_CONTROL_ID:
                full_wdev_control_pending = False
            running_replay = None
        if running_replay:
            row, _ = running_replay
            row["results"] = replay_metrics(root / "replays" / row["id"])
        queued = []
        for case in cases:
            if case["state"] != "queued":
                continue
            key = case["id"]
            directory = root / "training" / key
            stopped = read_json(directory / "pruned.json")
            if stopped:
                case.update(state="pruned", error=stopped["reason"])
                continue
            if read_json(directory / "result.json"):
                case["state"] = "scoring"
                scores[key] = score_pool.submit(score, root, source, case, prior)
                continue
            progress = read_json(directory / "progress.json")
            stage, reserve = stage_budget(progress, case["steps"])
            if use_split_critic(case, stage):
                reserve = split_allocator(case) + (SPLIT_CRITIC_STAGE_MIB - SPLIT_CRITIC_ALLOCATOR_MIB)
            completed = progress["stage"] * case["steps"] + progress["step"] if progress else 0
            remaining = (stage + 1) * case["steps"] - completed
            queued.append((case, directory, stage, reserve, remaining))
        queued.sort(key=lambda row: (not bool(row[0].get("solo")), -row[2],
                                     row[0]["variant"] != "temporal-locality", row[4]))
        solo_active = any(case.get("solo") for _, _, case in active.values())
        reserved = sum(c["reserved_mib"] for _, _, c in active.values())
        driver_reserved = max(0, sample["total"] - sample["used"] - sample["free"]) if sample else 0
        ceiling = max(0, sample["total"] - driver_reserved - headroom) if sample else None
        can_backfill = bool(active and sample)
        growth = 0
        for _, _, current in active.values():
            progress_path = root / "training" / current["id"] / "progress.json"
            try:
                fresh = progress_path.stat().st_mtime >= current["started"]
            except OSError:
                fresh = False
            progress = read_json(progress_path, {}) if fresh else {}
            allocated = progress.get("cuda_reserved_mib", 0)
            # A stage-4 worker stays under the same allocator cap across its low-resolution stages.
            # Require a fresh checkpoint before subtracting its measured reservation.
            stage = progress.get("stage")
            if (stage is None or not allocated or progress.get("step", 0) < 8
                    or (current["scheduled_stage"] > 4 and stage != current["scheduled_stage"])):
                can_backfill = False
                break
            growth += max(0, current["allocator_mib"] - allocated)
        blocked_by = None
        yielding = any(case.get("yielding") for _, _, case in active.values())
        packing = []
        replay_warming = running_replay and time.time() - running_replay[0]["started"] < REPLAY_STARTUP_SECONDS
        if queued and not full_wdev_control_pending and not replay_warming:
            preferred, _, preferred_stage, _, _ = queued[0]
            packing_key = (preferred["id"], preferred_stage)
            if time.monotonic() >= packing_attempts.get(packing_key, 0):
                packing = packing_workers(queued, active, sample, headroom, ram, ceiling, background)
        if not yielding and time.monotonic() - started_at >= 7:
            ready = [case for case in packing if time.time() - case["started"] >= 25]
            victim = max(ready, key=lambda case: (case["scheduled_stage"], case["started"]), default=None)
            if victim:
                (root / "logs" / f'{victim["id"]}.yield').touch()
                victim["yielding"] = yielding = True
                packing_target = packing_key
        # Admit the expensive stage as soon as the yielded worker releases its memory.
        if yielding or packing:
            blocked_by = "packing"
        for case, train_dir, stage, reserve, _ in queued:
            if replay_warming or full_wdev_control_pending:
                blocked_by = "replay"
                break
            if yielding or packing:
                break
            if solo_active or len(active) >= jobs:
                blocked_by = "concurrency"
                break
            # Stagger imports and data loading so free RAM and VRAM can settle before another admission.
            if ceiling is None or time.monotonic() - started_at < 7:
                blocked_by = "gpu-sample" if ceiling is None else "startup"
                break
            # Reusing an existing volume's shared grid avoids cold trace parsing.
            warm_early_stage = stage == 4 and any(worker[2]["input"] == case["input"]
                                                  and worker[2]["cover"] == case["cover"]
                                                  and worker[2].get("chunk_bytes") == case.get("chunk_bytes")
                                                  for worker in active.values())
            ram_floor = EARLY_STAGE_START_RAM_MIB if warm_early_stage else TRAIN_START_RAM_MIB
            if running_replay:
                ram_floor += OVERLAP_RAM_MARGIN_MIB
            if ram < ram_floor:
                blocked_by = "ram"
                continue
            if case.get("solo") and active:
                blocked_by = "retry"
                break
            estimated_room = ceiling - max(sample["used"], background + reserved)
            # NVML reports physical free space separately from driver-reserved memory.
            # Keep the normal two-worker admission model during warm-up, then use free space
            # to backfill a light worker while retaining every active allocator's growth margin.
            backfill = can_backfill and reserve + growth + headroom <= sample["free"]
            if reserve + headroom > sample["free"] or (reserve > estimated_room and not backfill):
                blocked_by = "vram"
                if packing_target == (case["id"], stage):
                    packing_attempts[packing_target] = time.monotonic() + 120
                    packing_target = None
                continue
            key = case["id"]
            resume = (train_dir / "stage.latest.pt").is_file()
            if train_dir.exists() and not resume:
                case.update(state="failed", error="输出目录缺少可恢复的检查点")
                continue
            log = (root / "logs" / f"{key}.log").open("ab")
            (root / "logs" / f"{key}.yield").unlink(missing_ok=True)
            split_critic = use_split_critic(case, stage)
            allocator_mib = split_allocator(case) if split_critic else reserve - 30
            if case.get("solo"):
                allocator_mib = ceiling - max(sample["used"], background) - 80
                reserve = allocator_mib + 80
            process = subprocess.Popen(train_argv(source, root, case, resume, stage, allocator_mib, split_critic),
                                       stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, "MALLOC_ARENA_MAX": "2"})
            active[key] = process, log, case
            case.update(state="training", pid=process.pid, started=time.time(),
                        reserved_mib=reserve, scheduled_stage=stage, allocator_mib=allocator_mib,
                        split_critic=split_critic)
            if packing_target == (key, stage):
                packing_target = None
            reserved += reserve
            started_at = time.monotonic()
            blocked_by = None
            break
        replay_ram_floor = replay_start_ram + OVERLAP_RAM_MARGIN_MIB * len(active)
        if (not running_replay and pending_replays and not yielding
                and ram >= replay_ram_floor and time.monotonic() - started_at >= 7):
            job = pending_replays.popleft()
            case, variant, profile, split = job
            name = f'{case["id"]}-{variant}-{profile}-{split}'
            row = dict(id=name, volume=case["volume"], variant=variant, profile=profile, split=split,
                       state="running", started=time.time(), results={})
            replay_rows[name] = row
            running_replay = row, replay_pool.submit(replay, root, source, simulator, job)
            started_at = time.monotonic()
        elif pending_replays and not running_replay and not queued and ram < replay_ram_floor:
            blocked_by = "replay-ram"
        visible = []
        for case in cases:
            key = case["id"]
            directory = root / key if case["state"] == "probe-complete" else root / "training" / key
            progress = read_json(directory / "progress.json")
            stage, next_mib = stage_budget(progress, case["steps"])
            if use_split_critic(case, stage):
                next_mib = split_allocator(case) + (SPLIT_CRITIC_STAGE_MIB - SPLIT_CRITIC_ALLOCATOR_MIB)
            visible.append(case | {"progress": progress, "next_mib": next_mib,
                                   "probe": read_json(directory / "development-probe.json")})
        done = all(c["state"] not in ("queued", "training", "scoring") for c in cases)
        done = done and len(selected_volumes) == len(volumes) and not (pending_replays or running_replay)
        publish(root / "status.json", dict(time=time.time(), state="complete" if done else "running",
                                         jobs=jobs, gpu=sample, cases=visible, targets=targets,
                                         vram_ceiling=ceiling, vram_reserved=reserved,
                                         vram_headroom=headroom, ram_available=ram, blocked_by=blocked_by,
                                         train_start_ram=TRAIN_START_RAM_MIB,
                                         early_stage_start_ram=EARLY_STAGE_START_RAM_MIB,
                                         replay_pending=len(pending_replays), replays=list(replay_rows.values())))
        publish(root / "gpu.json", list(samples))
        if done:
            break
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=max(2, os.cpu_count() or 2))
    parser.add_argument("--headroom", type=int, default=160, help="VRAM margin in MiB")
    parser.add_argument("--simulator", type=lambda path: Path(path).resolve())
    parser.add_argument("--replay-start-ram", type=int, default=REPLAY_START_RAM_MIB)
    config = parser.parse_args()
    if config.jobs < 1 or config.headroom < 0 or config.replay_start_ram < 1:
        parser.error("jobs and replay-start-ram must be positive and headroom must be nonnegative")
    main(config.root.resolve(), config.jobs, config.headroom, config.simulator, config.replay_start_ram)
