"""Run the timed LLGAN study with opportunistic use of a shared Windows GPU."""
import argparse
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
from threading import Thread
import time

from llgan_150 import CASES, HERE, METHODS, SEEDS
from run_llgan_150 import wsl_path
from run_ppgan_parallel import gpu_sample, publish, read_json


DEV = ("Financial1", "WebSearch1")
ARMS = {"base": (False, False), "clean": (True, False),
        "sequence": (False, True), "combined": (True, True)}
TARGETS = dict(zip(CASES, (
    dict(write=41, iops=3.99, cache=[41.9, 43.1], traffic=[3.507, 2.747], seconds=[27.471, 28.653], latency=85.6),
    dict(write=25, iops=5.87, cache=[80.8, 85.8], traffic=[10.103, 8.730], seconds=[39.244, 41.938], latency=82.4),
    dict(write=33, iops=8.79, cache=[77.8, 77.5], traffic=[24.645, 22.978], seconds=[83.310, 91.253], latency=82.8),
    dict(write=0, iops=2.75, cache=[0., 0.], traffic=[14.542, 12.703], seconds=[51.064, 49.882], latency=87.7),
)))
ACTIVE = {"queued", "running"}
GPU_ALLOCATOR_MIB = 384
GPU_ADMISSION_EXTRA_MIB = 1536
POLL = 2.


@dataclass
class Job:
    name: str
    kind: str
    case: str
    command: list
    result: Path
    limit: float
    epochs: int = 0
    dependencies: tuple = ()
    state: str = "queued"
    device: str = ""
    process: object = None
    start: float = 0.
    seconds: float = 0.
    attempts: list = field(default_factory=list)
    log: Path | None = None
    last_epoch: int = 0
    reason: str = ""
    cpu_only: bool = False
    progress: Path | None = None
    offset: int = 0
    epoch_curve: list = field(default_factory=list)

    def view(self, now):
        return dict(name=self.name, kind=self.kind, case=self.case, state=self.state,
            device=self.device, epochs=self.epochs, epoch=self.last_epoch, curve=self.epoch_curve,
            seconds=round(now-self.start if self.state == "running" else self.seconds, 1),
            reason=self.reason, attempts=self.attempts,
            rounds=(read_json(self.progress, {}) or {}).get("rounds") if self.progress else None)


def serve(root, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            files = {"/": ("index.html", "text/html; charset=utf-8"),
                     "/status.json": ("status.json", "application/json; charset=utf-8"),
                     "/summary.json": ("summary.json", "application/json; charset=utf-8"),
                     "/results.md": ("results.md", "text/markdown; charset=utf-8")}
            name, mime = files.get(self.path.split("?")[0], ("", ""))
            if not name or not (root / name).is_file():
                self.send_error(404)
                return
            payload = (root / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


class Study:
    def __init__(self, args):
        self.args = args
        self.root = args.out.resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "logs").mkdir()
        (self.root / "index.html").write_bytes((HERE / "llgan_study.html").read_bytes())
        self.start = time.monotonic()
        self.wall = time.time()
        self.deadline = self.start + args.minutes * 60
        self.replay_start_by = self.start + args.minutes * 60 * .60
        self.replay_end = self.deadline - min(15 * 60, args.minutes * 6)
        self.jobs = {}
        self.history = deque(maxlen=5000)
        self.events = deque(maxlen=50)
        self.selected = None
        self.selection_done = False
        self.pressure = 0
        self.stop = False
        self.last_gpu_end = 0.
        self.gpu = None
        self.peak = 0
        self.server = serve(self.root, args.port)
        self.replay_status = {}
        self.metrics_cache = {}
        self.cpu_env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                                     "OPENBLAS_NUM_THREADS": "1"}

    def event(self, message):
        self.events.append(dict(time=time.time(), message=message))
        print(message, flush=True)

    def metric(self, name, case, stage, out, deps=(), extra=(), limit=180):
        self.jobs[name] = Job(name, stage, case,
            [sys.executable, "-Bu", str(HERE / "llgan_study_metrics.py"), stage,
             "--case", case, "--out", str(out), *extra],
            self.root / case / "real.json" if stage == "real" else out,
            limit, dependencies=deps)

    def train(self, name, case, arm, epochs, seed, method="LLGAN", full=False):
        folder = self.root / name
        schema, src, count = CASES[case]
        clean, window = ARMS[arm]
        cmd = ["-Bu", str(HERE / "src/accurate.py"), "--schema", schema,
            "--input", str((HERE / src).resolve()), "--output", str(folder / "model"),
            "--records", "60000", "--generate", str(count if full else 12000),
            "--epochs", str(epochs), "--steps", "10", "--split-steps", "60",
            "--split-seed", "1204", "--batch", "100", "--width", "32", "--updates", "48",
            "--seed", str(seed), "--g-rounds", "3", "--threads", "1", "--eval-rows", "1024",
            "--normal-generator-output", "--method", method]
        if method in ("LLGAN", "WLLGAN"):
            cmd.append("--discriminator-feedback")
        if clean:
            cmd.extend(("--trim-training-windows", "0.001"))
        if window:
            cmd.append("--request-windows")
        kind = "train-confirmation" if full else "train-development" if epochs == 25 else "train-ranking"
        self.jobs[name] = Job(name, kind, case, cmd, folder / "model/result.json",
                              1250 if epochs == 100 else 600, epochs)

    def initial(self):
        for case in CASES:
            self.metric(f"input/{case}", case, "real", self.root)
        for case in DEV:
            prep = (f"input/{case}",)
            for arm in (*ARMS, "OGAN"):
                job_name = f"development/{case}/{arm}"
                self.train(job_name, case, arm if arm in ARMS else "base", 25, 1729,
                           method="OGAN" if arm == "OGAN" else "LLGAN")
                self.jobs[job_name].dependencies = prep
                path = self.root / job_name
                self.metric(f"score/{job_name}", case, "development", path / "score.json",
                            (job_name,), ("--run", str(path / "model")))
            self.metric(f"score/development/{case}/noise", case, "development",
                        self.root / "development" / case / "noise/score.json", prep)

    def freeze(self, force=False):
        if self.selection_done:
            return
        rows = {(case, arm): read_json(self.root / "development" / case / arm / "score.json")
                for case in DEV for arm in (*ARMS, "OGAN", "noise")}
        required = [rows[case, arm] for case in DEV for arm in ARMS]
        if not all(required) and not force:
            return
        choices = []
        for arm, (clean, window) in ARMS.items():
            if not all(rows[case, arm] for case in DEV):
                continue
            for decoder in ("native", "conditional"):
                by_case = {case: rows[case, arm]["variants"][decoder]["score"] for case in DEV}
                choices.append(dict(arm=arm, decoder=decoder, score=max(by_case.values()),
                                    interventions=int(clean)+int(window)+int(decoder!="native"), by_case=by_case))
        self.selection_done = True
        if not choices:
            self.event("开发评估无完整配对，确认阶段采用预设原版")
            choices.append(dict(arm="base", decoder="native", score=None, interventions=0, by_case={}))
        choices.sort(key=lambda x: (x["score"] is None, x["score"] or 0., x["interventions"], x["arm"], x["decoder"]))
        self.selected = dict(winner=choices[0], candidates=choices, complete_factorial=all(required))
        publish(self.root / "selection.json", self.selected)
        winner = choices[0]
        self.event(f"冻结配置 {winner['arm']} / {winner['decoder']}，启动四套数据的三种子确认")
        for seed in SEEDS:
            for case in CASES:
                name = f"confirmation/{case}/{seed}"
                self.train(name, case, winner["arm"], 100, seed, full=True)
                path = self.root / name
                self.metric(f"score/{name}", case, "confirmation", path / "score.json",
                            (name,), ("--run", str(path / "model"), "--decoder", winner["decoder"]), 360)
        for case in CASES:
            for method in METHODS:
                name = f"ranking/{case}/{method}"
                fresh = self.root / name / "model"
                confirm = f"confirmation/{case}/1729"
                dep = ()
                if method == "LLGAN" and winner["arm"] == "base":
                    path = self.root / confirm / "model"
                    dep = (confirm,)
                else:
                    # Only reuse checkpoints matching the full baseline protocol.
                    path = self.args.archive / "training" / f"{case}-{method}" if self.args.archive else fresh
                    record = read_json(path / "result.json", {}) or {}
                    cfg = record.get("config", {})
                    exact = dict(epochs=100, batch=100, width=32, steps=10, split_steps=60,
                                 seed=1729, split_seed=1204, updates=48, g_rounds=3,
                                 normal_generator_output=True, time_encoding="absolute",
                                 g_lr=.001, d_lr=.001, scale="minmax", records=60000)
                    if (any(cfg.get(k) != v for k, v in exact.items()) or cfg.get("request_windows")
                            or cfg.get("trim_training_windows", 0) or cfg.get("transition_weight", 0)
                            or cfg.get("sequence_weight", 0) or cfg.get("kernel_weight", 0)
                            or cfg.get("method") != method
                            or cfg.get("discriminator_feedback") != (method in ("LLGAN", "WLLGAN"))
                            or not (path / "trace.npz").is_file()):
                        self.train(name, case, "base", 100, 1729, method)
                        path, dep = fresh, (name,)
                self.metric(f"score/{name}", case, "ranking", self.root / name / "score.json",
                            dep, ("--run", str(path)))

    def enqueue_replays(self, now):
        confirmation = [j for j in self.jobs.values() if j.kind in ("train-confirmation", "confirmation")]
        if not confirmation or (any(j.state in ACTIVE for j in confirmation) and now < self.replay_start_by):
            return
        for case, (schema, source, records) in CASES.items():
            name = f"replay/{case}"
            if name in self.jobs:
                continue
            result = read_json(self.root / "confirmation" / case / "1729/score.json")
            if not result:
                continue
            path = self.root / name
            path.mkdir(parents=True, exist_ok=True)
            progress = path / "replay-progress.json"
            linux = f"/var/lib/llgan/validation/{self.root.name}/{case}"
            cmd = ["wsl", "-d", self.args.distro, "-u", "root", "--cd", "/", "--exec",
                   "bash", "-c", 'mkdir -p -- "${1%/*}" && shift && exec "$@"', "llgan", linux,
                   "timeout", "--signal=INT", "--kill-after=12s", "REPLAY_LIMIT", "python3", "-Bu",
                   wsl_path(HERE / "src/accurate_btreplay.py"), "--input", wsl_path(HERE / source),
                   "--run", wsl_path(Path(result["replay_path"])), "--output", linux,
                   "--executable", "/opt/llgan/src/btreplay", "--records", str(records),
                   "--real-control", "--instrumented", "--drop-empty-real", "--file-mib", "1024",
                   "--timeout", "110", "--repetitions", "3", "--progress", wsl_path(progress)]
            self.jobs[name] = Job(name, "replay", case, cmd, progress, 9*60,
                                  progress=progress)

    def launch(self, job, device, now):
        if job.epochs:
            output = job.result.parent
            if output.exists():
                output.rename(output.with_name(f"partial-attempt-{len(job.attempts)}"))
            python = str(self.args.cuda_python) if device == "GPU" else sys.executable
            cmd = [python, *job.command, "--device", "cuda:0" if device == "GPU" else "cpu"]
            if device == "GPU":
                cmd.extend(("--cuda-budget-mib", str(GPU_ALLOCATOR_MIB)))
        else:
            cmd = job.command.copy()
            if job.kind == "replay":
                remaining = min(job.limit, self.replay_end-now)
                cmd[cmd.index("REPLAY_LIMIT")] = f"{int(remaining)-14}s"
                job.limit = remaining + 2
        job.log = self.root / "logs" / ("-".join(job.name.split("/")) + f"-{len(job.attempts)+1}.log")
        with job.log.open("wb") as stream:
            job.process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                env=self.cpu_env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        job.state, job.device, job.start = "running", device, now
        job.offset, job.last_epoch, job.epoch_curve = 0, 0, []
        job.attempts.append(dict(device=device, started=time.time(), pid=job.process.pid,
                                 log=job.log.name, command=cmd))
        self.event(f"启动 {job.name} · {device}")

    def finish(self, job, now, status, reason=""):
        if job.device == "GPU":
            self.last_gpu_end = now
        job.seconds = now - job.start
        job.state, job.reason = status, reason
        job.attempts[-1].update(state=status, seconds=round(job.seconds, 2), reason=reason)
        self.event(f"{job.name} · {status}" + (f" · {reason}" if reason else ""))

    def stop_job(self, job):
        if job.process.poll() is not None:
            return
        if job.kind == "replay":
            # Let the Linux timeout deliver SIGINT and release its private loop device.
            job.process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            job.process.terminate()
        try:
            job.process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            job.process.kill()
            job.process.wait(timeout=4)

    def collect(self, now):
        for job in list(self.jobs.values()):
            if job.state != "running":
                continue
            if job.epochs:
                with job.log.open("rb") as stream:
                    stream.seek(job.offset)
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        job.offset += len(line)
                        try:
                            point = json.loads(line)
                            if "epoch" in point:
                                job.last_epoch = point["epoch"]
                                job.epoch_curve.append([point["epoch"], point["mmd2_linear"],
                                                        point.get("cuda_reserved_mib")])
                        except (ValueError, KeyError):
                            continue
            code = job.process.poll()
            if code is not None:
                data = read_json(job.result)
                if code == 0 and data:
                    self.finish(job, now, "done")
                elif job.kind == "replay" and data and data.get("rounds"):
                    self.finish(job, now, "partial", f"{data['rounds']}/3 轮，进程退出 {code}")
                else:
                    tail = job.log.read_bytes()[-3500:].decode("utf-8", errors="replace").strip().splitlines()
                    reason = f"退出 {code}" + (f" · {tail[-1]}" if tail else "")
                    self.finish(job, now, "failed", reason)
                    if job.device == "GPU":
                        job.state, job.cpu_only = "queued", True
                        self.event(f"{job.name} 加入 CPU 队列")
                continue
            if now - job.start > job.limit:
                if job.kind == "replay" and now < self.deadline - 10:
                    continue
                self.stop_job(job)
                self.finish(job, now, "timed-out", "超出任务时限")
                if job.device == "GPU":
                    job.state, job.cpu_only = "queued", True
            elif job.device == "GPU" and self.pressure >= 2:
                self.stop_job(job)
                self.finish(job, now, "yielded", "整卡空闲显存触及让行阈值")
                job.state, job.cpu_only = "queued", True
                self.pressure = 0

    def admission(self):
        if not self.gpu:
            return False
        recent = [p for p in self.history if p["time"] >= time.time()-12]
        return (len(recent) >= 3 and time.monotonic() - self.last_gpu_end >= 6
                and min(p["free"] for p in recent) >= self.args.reserve_mib + GPU_ADMISSION_EXTRA_MIB
                and max(p["utilization"] for p in recent) <= self.args.max_gpu_util)

    def dispatch(self, now):
        priority = {"real": 0, "development": 1, "train-development": 2,
                    "confirmation": 3, "train-confirmation": 4, "ranking": 5, "train-ranking": 6}
        for job in self.jobs.values():
            if job.state == "queued" and any(self.jobs[d].state not in ACTIVE | {"done"} for d in job.dependencies):
                job.state, job.reason = "skipped", "依赖任务未成功"
        pending = [j for j in self.jobs.values() if j.state == "queued"
                   and all(self.jobs[d].state == "done" for d in j.dependencies)]
        active = [j for j in self.jobs.values() if j.state == "running"]
        replay = next((j for j in pending if j.kind == "replay"), None)
        if replay and not any(j.kind == "replay" for j in active) and self.replay_end-now >= 120:
            self.launch(replay, "WSL", now)
            active.append(replay)
        work = sorted((j for j in pending if j.kind != "replay"), key=lambda j: priority[j.kind])
        # Give latency measurements exclusive use of this study's computing workload.
        if any(j.kind == "replay" for j in active):
            return
        gpu_active = any(j.device == "GPU" for j in active)
        if not gpu_active and self.args.cuda_python and self.admission():
            choice = next((j for j in work if j.epochs and not j.cpu_only), None)
            # Avoid initializing CUDA for a job with less than its normal work window left.
            if choice and self.replay_end-now >= 250:
                self.launch(choice, "GPU", now)
                work.remove(choice)
        slots = self.args.cpu_slots - sum(j.device == "CPU" for j in active)
        for job in work[:max(0, slots)]:
            if self.replay_end-now < (220 if job.epochs else 35):
                continue
            self.launch(job, "CPU", now)

    def take_sample(self):
        self.gpu = gpu_sample()
        if self.gpu:
            self.history.append(self.gpu)
            self.peak = max(self.peak, self.gpu["used"])
            self.pressure = self.pressure + 1 if self.gpu["free"] < self.args.reserve_mib else 0
        else:
            self.history.clear()
            self.pressure += 1

    def output(self, now, state):
        results = {}
        def metric_result(path):
            if path not in self.metrics_cache:
                value = read_json(path)
                if value is not None:
                    self.metrics_cache[path] = value
            return self.metrics_cache.get(path)
        for case in CASES:
            seeds = {str(seed): metric_result(self.root / "confirmation" / case / str(seed) / "score.json") for seed in SEEDS}
            scores = {method: metric_result(self.root / "ranking" / case / method / "score.json") for method in METHODS}
            partial = read_json(self.root / "replay" / case / "replay-progress.json")
            results[case] = dict(target=TARGETS[case], real=metric_result(self.root / case / "real.json"),
                                 seeds=seeds, ranking=scores, replay=summarize_replay(partial, TARGETS[case]))
        data = dict(state=state, started=self.wall, updated=time.time(), elapsed=round(now-self.start, 1),
            budget=self.args.minutes*60, port=self.args.port, gpu=self.gpu, peak=self.peak,
            reserve=self.args.reserve_mib, admission=self.args.reserve_mib+GPU_ADMISSION_EXTRA_MIB,
            can_admit=bool(self.args.cuda_python and self.admission()), history=list(self.history)[-540:],
            selection=self.selected, jobs=[j.view(now) for j in self.jobs.values()],
            events=list(self.events), results=results)
        publish(self.root / "status.json", data)
        if state != "running":
            data["history"] = list(self.history)
            publish(self.root / "summary.json", data)
            (self.root / "results.md").write_text(report(data), encoding="utf-8")
            html = (self.root / "index.html").read_text(encoding="utf-8")
            snapshot = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
            (self.root / "dashboard.html").write_text(html.replace("/* SNAPSHOT */ null", snapshot), encoding="utf-8")

    def run(self):
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        signal.signal(signal.SIGBREAK, lambda *_: setattr(self, "stop", True))
        self.initial()
        self.event(f"监控 http://127.0.0.1:{self.args.port}/，预算 {self.args.minutes} 分钟")
        state = "finished"
        try:
            while not self.stop:
                now = time.monotonic()
                self.take_sample()
                self.collect(now)
                self.freeze(now-self.start >= self.args.minutes*18)
                self.enqueue_replays(now)
                if now >= self.deadline - 8:
                    state = "budget-exhausted"
                    break
                if self.selection_done and not any(j.state in ACTIVE for j in self.jobs.values()):
                    break
                if now >= self.replay_end and not any(j.state == "running" for j in self.jobs.values()):
                    state = "budget-exhausted"
                    break
                self.dispatch(now)
                self.output(now, "running")
                time.sleep(POLL)
            if self.stop:
                state = "stopped"
        except BaseException:
            state = "error"
            raise
        finally:
            for job in self.jobs.values():
                if job.state == "running":
                    self.stop_job(job)
                    self.finish(job, time.monotonic(), "stopped", state)
                elif job.state == "queued":
                    job.state, job.reason = "skipped", state
            self.output(time.monotonic(), state)
            self.server.shutdown()


def summarize_replay(data, target):
    if not data:
        return None
    reports = data["reports"]
    def median(name, key):
        return statistics.median(r[key] for r in reports[name])
    def paired(name, key):
        return [100*abs(b[key]/a[key]-1) for a, b in zip(reports["real"], reports[name])]
    def error(name, key):
        return 100*abs(median(name, key)/median("real", key)-1)
    threshold = target["iops"]
    difference = error("generated", "completion_iops")
    control = error("real-control", "completion_iops")
    control_pairs = paired("real-control", "completion_iops")
    bins = {}
    for name, rows in reports.items():
        if all("observed_aio_latency_bin_counts" in r for r in rows):
            counts = [sum(column) for column in zip(*(r["observed_aio_latency_bin_counts"] for r in rows))]
            bins[name] = [100*x/sum(counts) for x in counts]
    status = ("不确定" if data["rounds"] < 3 or max(control, statistics.median(control_pairs)) > threshold
              else "本地通过" if difference <= threshold else "未达")
    return dict(rounds=data["rounds"], records=data["replay_records"],
        real_iops=median("real", "completion_iops"), generated_iops=median("generated", "completion_iops"),
        error=difference, threshold=threshold, control=control, control_pairs=control_pairs,
        paired=paired("generated", "completion_iops"), status=status,
        real_wall=median("real", "seconds"), generated_wall=median("generated", "seconds"),
        wall_error=error("generated", "seconds"), completion_error=error("generated", "completion_seconds"),
        real_completion=median("real", "completion_seconds"),
        generated_completion=median("generated", "completion_seconds"), bins=bins)


def report(data):
    def num(n):
        return "缺测" if n is None else f"{n:.3g}"
    selected = (data["selection"] or {}).get("winner", {})
    lines = ["# LLGAN 复现实验结果", "",
        f"状态 {data['state']} · 用时 {data['elapsed']/60:.1f} 分钟 · 配置 {selected.get('arm', '—')} / {selected.get('decoder', '—')}",
        "", "| 数据集 | MMD（三种子） | 真实/生成写 % | 真实/生成缓存 % | 真实/生成总 GB | IOPS 误差 / 阈值 / 真实副本 % | 判定 |",
        "|---|---|---|---|---|---|---|"]
    for case, item in data["results"].items():
        mmd = " / ".join(num(v["prefix"]["mmd"]) if v else "缺测" for v in item["seeds"].values())
        score, real, replay = item["seeds"].get("1729"), item["real"], item["replay"]
        def pair(key):
            if not score or not real:
                return "缺测"
            if key == "cache":
                return f"{100*real['full']['cache']:.2f} / {100*score['cache']:.2f}"
            return f"{real['full'][key]:.2f} / {score['full'][key]:.2f}"
        io = "缺测" if not replay else f"{replay['error']:.2f} / {replay['threshold']:.2f} / {replay['control']:.2f}"
        lines.append(f"| {case} | {mmd} | {pair('write_pct')} | {pair('cache')} | {pair('total_GB')} | {io} | {(replay or {}).get('status','缺测')} |")
    lines += ["", "## 结论边界", "",
        "MMD 使用本地固定 RBF 定义。设备回放使用 WSL2 Direct I/O 回环，原文使用 Samsung 850 PRO。"
        "缓存采用 1 GiB 冷 LRU。本地指标达标须结合数据和评估口径解释。",
        "", "图 7 原机开销、作者 MMD 与缓存设置的精确等价性仍待核验。后段指标、五架构曲线和逐轮回放见可视化与原始记录。",
        "", "## 未完成任务", ""]
    lines.extend(f"- {j['name']} · {j['state']} · {j['reason']}" for j in data["jobs"] if j["state"] != "done")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--cuda-python", type=Path)
    p.add_argument("--distro", default="LLGAN-Replay-22.04")
    p.add_argument("--minutes", type=int, default=150, choices=range(1, 151), metavar="1..150")
    p.add_argument("--port", type=int, default=8776)
    p.add_argument("--cpu-slots", type=int, default=4, choices=range(1, 9))
    p.add_argument("--reserve-mib", type=int, default=3072)
    p.add_argument("--max-gpu-util", type=int, default=60)
    args = p.parse_args()
    if args.cuda_python and not args.cuda_python.is_file():
        p.error("--cuda-python must point to an existing Python interpreter")
    if args.reserve_mib <= 0 or not 0 <= args.max_gpu_util <= 100:
        p.error("invalid GPU admission settings")
    Study(args).run()
