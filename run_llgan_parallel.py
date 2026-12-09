"""Run NAS 2024 LLGAN screening and publish local monitor data."""
import argparse
from collections import deque
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_ppgan_parallel import available_ram, gpu_sample, publish, read_json

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


def queue_priority(case):
    if case["stage"] == "diagnostic" and (
        case.get("arrival_comparison") or case["config"].get("sampling_manifest")
        or case.get("discriminator_feedback_study")
    ):
        return -3
    if case["stage"] == "baseline" and case["variant"] == "LLGAN":
        return -2
    if case["stage"] == "sensitivity" and case["variant"] in ("default-output", "normal-output"):
        return -2
    if case["id"].startswith("Financial1-fig7-grid-"):
        return 1
    if case["stage"] == "baseline" or case["id"].startswith("Financial1-fig7-"):
        return -1
    if case["stage"] == "confirm":
        return 0
    order = {"adapted": 1, "transitions": 2, "paper-write-ratio": 3,
             "transitions-write-ratio": 4, "minmax-stochastic": 5, "paper": 6,
             "adapted-feedback": 7}
    return order.get(case["variant"], 6)


def is_fig7_grid_case(case):
    return case["id"].startswith("Financial1-fig7-grid-")


def choose_cuda_case(queued, cases, active, fig7_slots):
    fig7_running = sum(is_fig7_grid_case(case) and case["id"] in active for case in cases)
    if fig7_running < fig7_slots:
        grid = [case for case in queued if is_fig7_grid_case(case)]
        if grid:
            # Cover the paper's preferred batch and timestep range first.
            return min(grid, key=lambda case: (case["config"]["batch"] not in (50, 100),
                                               case["config"]["steps"] not in (10, 15)))
    return queued[0]


def experiment_matrix(root):
    inputs, prior = root / "inputs", root.parent
    datasets = [
        ("Financial1", inputs / "Financial1.spc.bz2", "spc", 1000000),
        ("Systor-LUN0", inputs / "systor-official-single-file.csv.gz", "systor", 1000000),
        ("K5Cloud-v0", prior / "llgan-inputs/k5cloud-part001-volume0-full.csv.gz", "k5", 800000),
        ("WebSearch1", inputs / "WebSearch1.spc.bz2", "spc", 1000000),
        ("Systor-LUN1", prior / "llgan-systor-lun-sensitivity/inputs/LUN1-first60000.csv.gz", "systor", 1000000),
        ("Systor-LUN6", prior / "llgan-systor-lun-sensitivity/inputs/LUN6-first60000.csv.gz", "systor", 1000000),
        ("Financial2", inputs / "Financial2.spc.bz2", "spc", 1000000),
        ("WebSearch2", inputs / "WebSearch2.spc.bz2", "spc", 1000000),
    ]
    settings = {
        "paper": dict(discriminator_feedback=True),
        "paper-lr": dict(discriminator_feedback=True, g_lr=.0007, d_lr=.0013),
        "paper-t10": dict(discriminator_feedback=True, steps=10, batch=50),
        "paper-t15": dict(discriminator_feedback=True, steps=15, batch=100),
        "paper-layers": dict(discriminator_feedback=True, d_layers=2),
        "paper-width": dict(discriminator_feedback=True, width=128),
        "adapted": dict(scale="rank", stochastic_opcode=True, sequence_weight=5),
        "adapted-feedback": dict(scale="rank", stochastic_opcode=True, sequence_weight=5,
                                 discriminator_feedback=True),
        "transitions": dict(scale="rank", stochastic_opcode=True, sequence_weight=5, transition_weight=4),
        "minmax-stochastic": dict(stochastic_opcode=True, discriminator_feedback=True),
        "paper-write-ratio": dict(discriminator_feedback=True, match_train_write_ratio=True),
        "transitions-write-ratio": dict(scale="rank", stochastic_opcode=True, sequence_weight=5,
                                        transition_weight=4, match_train_write_ratio=True),
    }
    cases = []
    for variant, options in settings.items():
        for i, (dataset, path, schema, full_rows) in enumerate(datasets):
            if i >= 4 and variant not in ("paper", "adapted", "transitions"):
                continue
            train = dict(records=60000, epochs=12, generate=full_rows, split_steps=60,
                         steps=12, batch=100, eval_rows=4096, threads=1, **{"input": str(path), "schema": schema})
            train.update(options)
            cases.append(dict(id=f"{dataset}-{variant}", dataset=dataset, variant=variant,
                              config=train, stage="screen", state="queued"))
    return cases


def history(path, offset, destination):
    if not path.is_file():
        return offset
    with path.open("rb") as stream:
        stream.seek(offset)
        while line := stream.readline():
            if not line.endswith(b"\n"):
                break
            offset = stream.tell()
            if line.startswith(b"{"):
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if "epoch" in item:
                    destination.append(item)
    return offset


def run_child(argv, path):
    with path.open("ab") as output:
        return subprocess.Popen(argv, stdout=output, stderr=subprocess.STDOUT)


class RecoveredTraining:
    def __init__(self, process, result):
        self.process = process
        self.pid = process.pid
        self.result = result

    def poll(self):
        if self.process.is_running():
            return None
        return 0 if self.result.is_file() else 1


def recover_windows_workers(root, cases, active):
    if sys.platform != "win32":
        return
    import psutil

    previous = read_json(root / "status.json", {}).get("cases", [])
    unpublished = read_json(root / "status.tmp", {}).get("cases", [])
    live = {row["id"]: row for row in (*previous, *unpublished)
            if row.get("state") == "running" and row.get("pid") and "budget_mib" in row}
    for case in cases:
        key = case["id"]
        saved = live.get(key)
        if not saved:
            continue
        output = root / "training" / key
        try:
            process = psutil.Process(saved["pid"])
            command = process.cmdline()
            script = root / "source" / "accurate.py"
            if str(script) not in command and not any(Path(arg) == script for arg in command):
                continue
            index = command.index("--output")
            if Path(command[index + 1]) != output or not process.is_running():
                continue
        except (psutil.Error, ValueError, IndexError):
            continue
        active[key] = RecoveredTraining(process, output / "result.json"), saved["budget_mib"]
        case.update(state="running", pid=process.pid, budget_mib=saved["budget_mib"],
                    attempts=saved.get("attempts", 1),
                    execution_device=saved.get("execution_device", "cuda"))


def failure(log_path, status):
    with log_path.open("rb") as log:
        log.seek(max(0, log_path.stat().st_size - 4000))
        return log.read().decode("utf-8", errors="replace").strip().splitlines()[-1:] or [f"Exit {status}"]


def cuda_retryable(reason):
    error = reason.lower()
    return ("out of memory" in error or "cublas_status_internal_error" in error
            or "cublas_status_alloc_failed" in error)


def train_argv(source, output, config, budget):
    argv = [sys.executable, "-Bu", str(source / "accurate.py"), "--output", str(output),
            "--cuda-budget-mib", str(budget)]
    for key, value in config.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        else:
            argv.extend((flag, str(value)))
    return argv


def score_argv(source, output, score, config):
    return [sys.executable, "-Bu", str(source / "accurate_evaluate.py"),
            "--input", config["input"], "--run", str(output), "--output", str(score)]


def score_view(score):
    recent = {k: score[k] for k in ("mmd_mean", "write_fraction_abs_error_pp", "mmd2_repeat_range")}
    recent["device"] = score["config"].get("device", "cuda")
    for group in ("validation", "generated"):
        recent[group] = {k: score[group][k] for k in ("write_fraction", "size_mean_bytes", "records")}
    return recent


def run(args):
    root = args.root.resolve()
    source = root / "source"
    log_dir, training, scores = (root / name for name in ("logs", "training", "scores"))
    for path in (log_dir, training, scores):
        path.mkdir(exist_ok=True)
    lock = (root / "scheduler.lock").open("a")
    if sys.platform == "win32":
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cases = [] if args.queue_only else experiment_matrix(root)
    calibration = root / "extra_cases.json"
    gpu_history = deque(read_json(root / "gpu.json", [])[-1800:], maxlen=1800)
    active, offsets = {}, {}
    running_score = None
    last_start = 0
    gpu_wait_since = None
    previous_peak = read_json(root / "status.json", {}).get("peak_mib", 0)
    peak = max(previous_peak, max((point["used"] for point in gpu_history), default=0))
    stopping, recovering = False, True

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    while True:
        known = {case["id"] for case in cases}
        for case in read_json(calibration, []):
            if case["id"] not in known:
                cases.append(dict(case, state="queued"))
                known.add(case["id"])
        if recovering:
            recover_windows_workers(root, cases, active)
            recovering = False
        sample = gpu_sample()
        if sample:
            gpu_history.append(sample)
            peak = max(peak, sample["used"])
        ram = available_ram()
        limit = sample["total"] - args.headroom if sample else None
        for case in cases:
            key = case["id"]
            log = log_dir / f"{key}.log"
            epochs = case.setdefault("history", [])
            offsets[key] = history(log, offsets.get(key, 0), epochs)
            if key in active:
                process, _ = active[key]
                code = process.poll()
                if code is not None:
                    del active[key]
                    case.pop("pid", None)
                    if code != 0 or not (training / key / "result.json").exists():
                        reason = failure(log, code)[0]
                        attempts = case.get("attempts", 0)
                        retry = (case.get("execution_device") == "cuda" and attempts == 1
                                 and cuda_retryable(reason) and not (training / key).exists())
                        case.update(state="queued" if retry else "failed", error=reason)
                        if retry:
                            case["retry_with_larger_budget"] = "out of memory" in reason.lower()
                            log.rename(log.with_suffix(".attempt1.log"))
                            offsets[key] = 0
                            epochs.clear()
            score = scores / f"{key}.json"
            if key in active:
                continue
            result = read_json(score)
            if result:
                case.update(state="scored", metrics=score_view(result))
                case.pop("error", None)
            elif case["state"] == "failed":
                continue
            elif (training / key / "result.json").is_file():
                case["state"] = "awaiting-score"
            elif not Path(case["config"]["input"]).is_file():
                case.update(state="missing-input", error="输入文件缺失")
        if running_score:
            process, case = running_score
            code = process.poll()
            if code is not None:
                if code != 0 or not read_json(scores / f"{case['id']}.json"):
                    err_path = log_dir / (case["id"] + ".score.log")
                    case.update(state="failed", error=failure(err_path, code)[0])
                running_score = None
            else:
                case["state"] = "scoring"
        wait_reason = None
        if not stopping and not running_score and ram >= 1450:
            candidate = next((c for c in cases if c["state"] == "awaiting-score"), None)
            if candidate:
                key = candidate["id"]
                argv = score_argv(source, training / key, scores / f"{key}.json", candidate["config"])
                running_score = run_child(argv, log_dir / f"{key}.score.log"), candidate
                candidate["state"] = "scoring"
        queued = sorted((case for case in cases if case["state"] == "queued" and
                         case["config"].get("device", "cuda") == "cuda"),
                        key=queue_priority)
        if queued and not stopping and not args.cpu_only:
            candidate = choose_cuda_case(queued, cases, active, args.fig7_slots)
            budget = args.cuda_budget * (2 if candidate.get("retry_with_larger_budget") else 1)
            reserve = budget + 550
            unobserved = sum(active_budget + 550 for key, (_, active_budget) in active.items()
                             if active_budget and not offsets.get(key))
            if not sample:
                wait_reason = "telemetry"
            elif ram < (3500 if len(active) >= 4 else 1500):
                wait_reason = "ram"
            elif len(active) >= args.jobs:
                wait_reason = "parallel"
            elif (max((point["used"] for point in gpu_history if sample["time"] - point["time"] <= 21),
                      default=sample["used"]) + reserve + unobserved > limit
                  or sample["free"] - reserve - unobserved < args.headroom):
                wait_reason = "vram"
            elif time.monotonic() - last_start >= 7:
                key = candidate["id"]
                output = training / key
                if output.exists():
                    candidate.update(state="failed", error="输出目录存在但缺少完整结果")
                else:
                    argv = train_argv(source, output, candidate["config"], budget)
                    process = run_child(argv, log_dir / f"{key}.log")
                    active[key] = process, budget
                    candidate.update(state="running", pid=process.pid, budget_mib=budget,
                                     attempts=candidate.get("attempts", 0) + 1, execution_device="cuda")
                    candidate.pop("error", None)
                    last_start = time.monotonic()
        now = time.monotonic()
        if wait_reason == "vram":
            if gpu_wait_since is None:
                gpu_wait_since = now
        else:
            gpu_wait_since = None
        if not stopping and len(active) < args.jobs and ram >= 2800 and now - last_start >= 7:
            cpu_active = sum(budget == 0 for _, budget in active.values())
            cpu_case = next((case for case in cases if case["state"] == "queued" and
                             case["config"].get("device") == "cpu"), None)
            if cpu_case is None and gpu_wait_since is not None and now - gpu_wait_since >= 120:
                cpu_case = next((case for case in queued if case["stage"] in ("screen", "sensitivity")
                                 and queue_priority(case) >= 0 and "device" not in case["config"]), None)
            if cpu_case and cpu_active < 2:
                key = cpu_case["id"]
                output = training / key
                if output.exists():
                    cpu_case.update(state="failed", error="输出目录存在但缺少完整结果")
                else:
                    config = dict(cpu_case["config"], device="cpu", threads=2)
                    argv = train_argv(source, output, config, 0)
                    process = run_child(argv, log_dir / f"{key}.log")
                    active[key] = process, 0
                    cpu_case.update(state="running", pid=process.pid, budget_mib=0, attempts=1,
                                    execution_device="cpu")
                    last_start = time.monotonic()
        if stopping:
            wait_reason = "draining"
        publish(root / "status.json", dict(time=time.time(), gpu=sample, peak_mib=peak,
                                         limit_mib=limit, ram_mib=ram, wait_reason=wait_reason,
                                         parallel_limit=args.jobs, cases=cases))
        publish(root / "gpu.json", list(gpu_history))
        if stopping and not active and not running_score:
            return
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--queue-only", action="store_true", help="Only run configurations in extra_cases.json")
    parser.add_argument("--cpu-only", action="store_true", help="Run only cases that explicitly request CPU")
    parser.add_argument("--headroom", type=int, default=480, help="physical GPU memory to leave free (MiB)")
    parser.add_argument("--cuda-budget", type=int, default=384, help="PyTorch allocator allowance per worker (MiB)")
    parser.add_argument("--fig7-slots", type=int, default=0,
                        help="Give up to this many CUDA workers priority for pending Fig. 7 grid cases")
    args = parser.parse_args()
    if min(args.jobs, args.headroom, args.cuda_budget) <= 0:
        parser.error("jobs, headroom and cuda budget must be positive")
    if not 0 <= args.fig7_slots <= args.jobs:
        parser.error("Fig. 7 slots must be between zero and the total jobs")
    run(args)
