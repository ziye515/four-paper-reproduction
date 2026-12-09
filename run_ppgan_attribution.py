"""Run the PPGAN attribution matrix on a shared GPU from WSL."""

import argparse
from collections import deque
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_ppgan_parallel import available_ram, gpu_sample, publish, read_json, train_argv


SEEDS = (1729, 2718, 31415)
STAGES = {4: (400, 620), 5: (1200, 1450), 6: (3300, 3540)}
TERMINAL = {"done", "pruned", "failed"}


def matrix(prior):
    cases = []
    for head, budgets, seeds in (("sparse", (192, 512), SEEDS), ("relu", (192,), SEEDS)):
        for budget in budgets:
            for seed in seeds:
                cases.append(dict(id=f"{head}-{budget}-s{seed}", volume="wdev_0", head=head, steps=budget, seed=seed,
                                  fade=64, batch=4, microbatch=1, lr=.001, cover=True,
                                  chunk_bytes=8000000, moment_weight=2, address_profile_weight=1, sqrt_hist=False,
                                  histogram_tanh_probability=True, input=str(
                                      prior / "inputs/wdev_0-first-16384MB.npz")))
    return cases


def worker(argv, log):
    with log.open("ab") as stream:
        return subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "MALLOC_ARENA_MAX": "2",
                                     "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})


def gpu_matrix(args):
    root, prior, source = args.root, args.prior, args.source
    cases = matrix(prior)
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    active = {}
    previous = {row["id"]: row for row in read_json(root / "status.json", {}).get("training", [])}
    states = {case["id"]: dict(state="queued", retries=previous.get(case["id"], {}).get("retries", 0),
                             yields=previous.get(case["id"], {}).get("yields", 0))
              for case in cases}
    history = deque(maxlen=900)
    stop = False
    last_start = float("-inf")
    gpu_available_at = 0
    next_pack = 0
    cpu = None
    scoring = None
    summarized = False

    def interrupted(signum, frame):
        nonlocal stop
        stop = True

    def progress(key):
        return read_json(root / "training" / key / "progress.json", {})

    def request_yield(key):
        if states[key]["state"] != "yielding":
            (logs / f"{key}.yield").touch()
            states[key].update(state="yielding", yields=states[key]["yields"] + 1)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with (root / "scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root / "cpu-turn").unlink(missing_ok=True)
        for case in cases:
            for stage, (cap, _) in STAGES.items():
                train_argv(source, root, case, False, stage, cap, stage == 6)
        while True:
            now = time.time()
            for key, process in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[key]
                case_dir = root / "training" / key
                state = states[key]
                state.pop("pid", None)
                if code == 0:
                    state["state"] = ("pruned" if (case_dir / "pruned.json").is_file() else
                                      "done" if read_json(case_dir / "result.json") else "queued")
                    continue
                log = (logs / f"{key}.log").read_text(errors="replace")[-5000:]
                if ("out of memory" in log.lower() or "alloc_failed" in log.lower()) and state["retries"] < 4:
                    state["retries"] += 1
                    state["state"] = "queued"
                    gpu_available_at = now + 25
                    if case_dir.is_dir() and not (case_dir / "stage.latest.pt").exists():
                        case_dir.rename(case_dir.with_name(f"{key}.attempt-{time.time_ns()}"))
                else:
                    state.update(state="failed", error=log[-700:])
            ram = available_ram()
            if not stop and cpu is None and (source.parent / "ppgan_attribution.py").is_file():
                cmd = [sys.executable, str(source.parent / "ppgan_attribution.py"), "cpu",
                       "--root", str(root), "--prior", str(prior)]
                cpu = worker(cmd, logs / "cpu.log")
            health = read_json(root / "sanity.json", {})
            if cpu is not None and cpu.poll() not in (None, 0) and not health:
                health = dict(passed=False, error="CPU diagnostics exited before the training checks")
            gpu = gpu_sample()
            if gpu:
                history.append(gpu)
            paused = stop or (root / "pause-gpu").exists()
            cpu_turn = (root / "cpu-turn").exists()
            if active:
                if paused:
                    for key in active:
                        request_yield(key)
                elif gpu is None or gpu["free"] < args.pressure or ram < 750 or (cpu_turn and len(active) > 2):
                    key = (min(active, key=lambda item: states[item]["target_stage"]) if cpu_turn
                           and gpu is not None and gpu["free"] >= args.pressure
                           else max(active, key=lambda item: states[item]["need_mib"]))
                    if not any(states[item]["state"] == "yielding" for item in active):
                        request_yield(key)
                    if gpu is None or gpu["free"] < args.pressure or ram < 750:
                        gpu_available_at = now + 25
            queued = []
            for case in cases:
                key = case["id"]
                state = states[key]
                if key in active or state["state"] in TERMINAL:
                    continue
                case_dir = root / "training" / key
                if read_json(case_dir / "result.json"):
                    state["state"] = "done"
                    continue
                if read_json(case_dir / "pruned.json"):
                    state["state"] = "pruned"
                    continue
                if health and not health.get("passed"):
                    state.update(state="failed", error="Implementation checks failed; see sanity.json and cpu.log")
                    continue
                saved = progress(key)
                stage = max(4, min(6, saved.get("stage", 0) + (saved.get("step", 0) >= case["steps"])))
                cap, need = STAGES[stage]
                extra = min(900, state["retries"] * 240)
                if extra and active:
                    continue
                queued.append((case, stage, cap + extra, need + extra))
            # Newly launched workers may still grow to their allocator cap.
            growth = 0
            growth_by_job = {}
            for key in active:
                info = states[key]
                saved = progress(key)
                pfile = root / "training" / key / "progress.json"
                fresh = pfile.exists() and pfile.stat().st_mtime >= info["started"]
                reserved = saved.get("cuda_reserved_mib", 0) if fresh else 0
                growth_by_job[key] = max(0, (info["cap_mib"] if reserved else info["need_mib"]) - reserved)
                growth += growth_by_job[key]
            queued.sort(key=lambda row: (-row[1], row[0]["steps"], row[0]["seed"]))
            blocked = ("paused" if paused else "implementation-check" if not health else
                       "replay-memory" if cpu_turn else
                       "system-memory" if ram < (3000 if active else 2600) else "shared-gpu")
            job_limit = min(args.jobs, 2) if cpu_turn else args.jobs
            if (queued and queued[0][1] == 6 and gpu and not paused and not cpu_turn and now >= next_pack
                    and not any(states[key]["state"] == "yielding" for key in active)):
                need = queued[0][3] + args.headroom + growth
                if (gpu["free"] < need or ram < 3000 or len(active) >= job_limit):
                    smaller = [key for key in active if states[key]["target_stage"] < 6
                               and now - states[key]["started"] > 45]
                    reclaim = sum(progress(key).get("cuda_reserved_mib", 0) + 80 + growth_by_job[key]
                                  for key in smaller)
                    if smaller and gpu["free"] + reclaim >= need:
                        victim = max(smaller, key=lambda key: states[key]["target_stage"])
                        request_yield(victim)
                        next_pack = now + 35
                        blocked = "packing"
            if (gpu and health.get("passed") and not paused and now >= gpu_available_at
                    and now - last_start >= 8 and len(active) < job_limit
                    and not any(states[key]["state"] == "yielding" for key in active)):
                for case, stage, cap, need in queued:
                    if ram < (3000 if active else 2600) or gpu["free"] < need + growth + args.headroom:
                        continue
                    key = case["id"]
                    train_dir = root / "training" / key
                    resume = (train_dir / "stage.latest.pt").is_file()
                    if train_dir.is_dir() and not resume:
                        train_dir.rename(train_dir.with_name(f"{key}.attempt-{time.time_ns()}"))
                    (logs / f"{key}.yield").unlink(missing_ok=True)
                    cmd = train_argv(source, root, case, resume, stage, cap, stage == 6)
                    active[key] = worker(cmd, logs / f"{key}.log")
                    states[key].update(state="training", pid=active[key].pid,
                                       cap_mib=cap, need_mib=need, started=now, target_stage=stage)
                    blocked = None
                    last_start = now
                    break
            train_done = all(state["state"] in TERMINAL for state in states.values())
            scores_required = any(state["state"] == "done" for state in states.values())
            if not stop and scoring is None and scores_required:
                cmd = [sys.executable, str(source.parent / "ppgan_attribution.py"), "score",
                       "--root", str(root), "--prior", str(prior)]
                scoring = worker(cmd, logs / "score.log")
            publish(root / "status.json", dict(time=now, gpu=gpu, history=list(history), ram_mib=ram,
                    headroom_mib=args.headroom, pressure_mib=args.pressure, blocked=blocked,
                    training_done=train_done, cpu_exit=cpu.poll() if cpu is not None else None,
                    score_exit=scoring.poll() if scoring is not None else None,
                    training=[{**case, **states[case["id"]], "progress": progress(case["id"])}
                              for case in cases]))
            if (not summarized and cpu is not None and cpu.poll() is not None and train_done
                    and (not scores_required or (scoring is not None and scoring.poll() is not None))):
                from summarize_ppgan_attribution import results
                publish(root / "summary.json", results(root))
                summarized = True
            if stop and not active:
                for process in (cpu, scoring):
                    if process and process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                return
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "prior", "source"):
        parser.add_argument("--" + option, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--headroom", type=int, default=700, help="Free MiB preserved when admitting workers")
    parser.add_argument("--pressure", type=int, default=550, help="Free MiB below which a worker yields")
    args = parser.parse_args()
    if not 0 <= args.pressure <= args.headroom or args.jobs < 1:
        parser.error("need 0 <= pressure <= headroom and at least one worker")
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "training").mkdir(exist_ok=True)
    gpu_matrix(args)
