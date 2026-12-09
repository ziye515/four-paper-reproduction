"""Serve a read-only monitor over the Windows loopback interface."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from statistics import median
from threading import Lock
import time
from urllib.parse import urlsplit


def serve(run, port, page=None, replay_root=None):
    llgan = page is not None and page.name == "llgan_monitor.html"
    routes = {
        "/": (page or Path(__file__).with_name("ppgan_monitor.html"), "text/html; charset=utf-8"),
        "/api/status": (run / "status.json", "application/json; charset=utf-8"),
        "/api/gpu": (run / "gpu.json", "application/json; charset=utf-8"),
        "/api/systems": (run / "systems.json", "application/json; charset=utf-8"),
    }
    after_training = deque(maxlen=1200)
    sample_lock = Lock()

    def ppgan_telemetry(path):
        state = json.loads((run / "status.json").read_bytes())
        if state.get("state") != "complete":
            return json.dumps(state).encode() if path == "/api/status" else (run / "gpu.json").read_bytes()
        from run_ppgan_parallel import gpu_sample
        with sample_lock:
            if not after_training or time.time() - after_training[-1]["time"] >= 3:
                current = gpu_sample()
                if current is not None:
                    after_training.append(current)
            if path == "/api/status":
                state["gpu"] = after_training[-1] if after_training else None
                return json.dumps(state).encode()
            previous = json.loads((run / "gpu.json").read_bytes())
            return json.dumps(previous + list(after_training)).encode()

    def rotation_results():
        rows = []
        for directory, variant, pairs in (
            ("s1729", "short", ("base", "short")),
            ("s2191", "short", ("base", "short")),
            ("s3727", "short", ("base", "short")),
            ("s1729-joint", "joint-rotation", ("joint", "joint-rotation")),
            ("s2191-joint", "joint-rotation", ("joint", "joint-rotation")),
            ("s3727-joint", "joint-rotation", ("joint", "joint-rotation")),
        ):
            folder = run / "address-rotation" / directory
            row = {"id": directory}
            for key, file in (("cache", "cache.json"), ("score", f"{variant}-mmd.json"),
                              ("replay", "replay/result.json")):
                try:
                    data = json.loads((folder / file).read_bytes())
                except (OSError, ValueError):
                    continue
                if key == "cache":
                    row[key] = {capacity: [100 * methods[name]["request_hit_rate"]
                                           for name in ("real", *pairs)]
                                for capacity, methods in data["results_by_capacity_mib"].items()}
                elif key == "score":
                    row["mmd"] = data["mmd_mean"]
                else:
                    row["aio"] = [100 * data["comparisons"][name]["internal_completion"]["iops_relative_error"]
                                  for name in ("generated", "rotation")]
            rows.append(row)
        return json.dumps(rows).encode("utf8")

    def long_replay_results():
        rows = []
        fixed = (
            ("financial", "Financial1", 3.99, 9, None),
            ("Financial1-period-sample", "Financial1 · 同场抽样方式对照", 3.99, 9, "period-sample"),
            ("Financial1-period-sample-fixed-bunch", "Financial1 · 分段抽样与固定每批八条", 3.99, 9, None),
            ("Financial1-period-sector-independent", "Financial1 · 独立后段连续扇区对照", 3.99, 16, "sector-run"),
            ("Financial1-period-sector-runs", "Financial1 · 全长连续扇区四路对照", 3.99, 16, "sector-run"),
            ("Financial1-period-hot-independent", "Financial1 · 独立后段高频地址对照", 3.99, 16, "hot-addresses"),
            ("Financial1-period-hot-full", "Financial1 · 全长高频地址对照", 3.99, 16, "hot-addresses"),
            ("Financial1-period-time-encoding", "Financial1 · 分段抽样时间表示对照", 3.99, 16, "log-iat"),
            ("Financial1-period-time-hot-independent", "Financial1 · 对数间隔与高频地址独立后段", 3.99, 16, "hot-addresses"),
            ("Financial1-period-time-hot-full", "Financial1 · 对数间隔与高频地址全长对照", 3.99, 16, "hot-addresses"),
            ("Financial1-paper-size-suffix", "Financial1 · 论文结构版请求大小校准（独立后段）", 3.99, 16, "size"),
            ("Financial1-paper-size-full", "Financial1 · 论文结构版请求大小校准（全长）", 3.99, 16, "size"),
            ("Financial1-volume-mix-hot-suffix", "Financial1 · 联合校准后段", 3.99, 16, "mix-hot"),
            ("Financial1-volume-mix-hot-full", "Financial1 · 联合校准全长", 3.99, 16, "mix-hot"),
            ("Financial1-WLCGAN-recovered", "Financial1 · WLCGAN 全长", 3.99, 18, None),
            ("K5Cloud-v0-period-time-encoding", "K5Cloud 卷 0 · 分段抽样时间表示对照", 5.87, 16, "log-iat"),
            ("Systor-LUN1-period-time-encoding", "Systor LUN1 · 分段抽样时间表示对照", 8.79, 16, "log-iat"),
            ("Systor-LUN0-paper-size-suffix", "Systor LUN0 · 论文结构版请求大小校准（独立后段）", 8.79, 16, "size"),
            ("Systor-LUN0-paper-size-full", "Systor LUN0 · 论文结构版请求大小校准（全长）", 8.79, 16, "size"),
            ("Systor-sorted-LUN0-rotation-size-full", "Systor LUN0 · 平移与大小校准全长", 8.79, 16, "size"),
            ("Systor-sorted-LUN0-rotation-size-suffix", "Systor LUN0 · 平移与大小校准后段", 8.79, 16, "size"),
            ("Systor-2016022210-LUN0-retention-full", "Systor 2016022210 LUN0 · 地址平移全长", 8.79, 16, "period6000"),
            ("K5Cloud-v0", "K5Cloud 卷 0", 5.87, 9, None),
            ("K5Cloud-v0-period-sample", "K5Cloud 卷 0 · 分段抽样", 5.87, 9, None),
            ("K5Cloud-v0-period-full-fixed-bunch", "K5Cloud 卷 0 · 固定每批八条", 5.87, 9, None),
            ("K5Cloud-v0-period-independent", "K5Cloud 卷 0 · 独立后段", 5.87, 9, None),
            ("K5Cloud-v0-period-sector-runs", "K5Cloud 卷 0 · 连续扇区四路对照", 5.87, 16, "sector-run"),
            ("K5Cloud-v0-phase-sector-suffix", "K5Cloud 卷 0 · 分阶段校准与连续扇区 · 后段", 5.87, 16, "phase-sector"),
            ("K5Cloud-v0-phase-sector-full", "K5Cloud 卷 0 · 分阶段校准与连续扇区 · 全长", 5.87, 16, "phase-sector"),
            ("K5Cloud-v0-phase-sector-suffix-sparse128", "K5Cloud 卷 0 · 分阶段校准与连续扇区 · 128 GiB 后段", 5.87, 16, "phase-sector"),
            ("K5Cloud-v0-phase-address-only-suffix", "K5Cloud 卷 0 · 仅连续扇区地址对照 · 后段", 5.87, 32, "phase-sector"),
            ("K5Cloud-v0-phase-sector-suffix-paced1000", "K5Cloud 卷 0 · 1000 倍时间回放 · 后段", 5.87, 16, "phase-sector"),
            ("K5Cloud-v10", "K5Cloud 卷 10 · 适配 LLGAN", 5.87, 9, None),
            ("systor", "Systor LUN1", 8.79, 9, None),
            ("systor-stitched", "Systor LUN1 · 分段时间轴", 8.79, 9, None),
            ("systor-timing-matched/replay", "Systor LUN1 · 同场时间轴对照", 8.79, 18, "stitched"),
            ("Systor-LUN1-period-sample", "Systor LUN1 · 同场抽样方式对照", 8.79, 9, "period-sample"),
            ("systor-period-sample-post-development", "Systor LUN1 · 独立后段", 8.79, 9, "period-sample"),
            ("WebSearch1", "WebSearch1", 2.75, 9, None),
            ("WebSearch1-log-iat", "WebSearch1 · 同场到达间隔对照", 2.75, 9, "log-iat"),
            ("WebSearch1-log-iat-control", "WebSearch1 · 对数间隔与真实副本", 2.75, 18, None),
            ("WebSearch1-log-iat-sector-runs", "WebSearch1 · 对数间隔与连续扇区解码", 2.75, 9, None),
            ("WebSearch1-log-iat-sector-runs-matched", "WebSearch1 · 连续扇区四路复测", 2.75, 32, "sector-run"),
            ("WebSearch1-log-iat-tile-rotation", "WebSearch1 · 地址块平移四路对照", 2.75, 16, "rotated"),
            ("WebSearch1-short-jumps-suffix", "WebSearch1 · 同卷短距离跳跃 · 后段", 2.75, 16, "short-jumps"),
            ("WebSearch1-short-jumps-full", "WebSearch1 · 同卷短距离跳跃 · 全长", 2.75, 16, "short-jumps"),
        )
        baselines = tuple(
            (f"{dataset}-{model}", f"{label} · {model} 全长", target, 18, None)
            for dataset, label, target, models in (
                ("Systor-LUN0", "Systor LUN0", 8.79, ("LLGAN", "OGAN", "LCGAN", "WLCGAN", "WLLGAN")),
                ("K5Cloud-v0", "K5Cloud 卷 0", 5.87, ("LLGAN", "OGAN", "LCGAN", "WLCGAN", "WLLGAN")),
                ("WebSearch1", "WebSearch1", 2.75, ("LLGAN", "OGAN", "LCGAN", "WLCGAN", "WLLGAN")),
                ("Financial1", "Financial1", 3.99, ("LLGAN", "OGAN", "LCGAN", "WLLGAN")),
            )
            for model in models
        )
        confirmations = tuple(
            (f"Financial1-period-mix-confirm-{seed}-{scope}",
             f"Financial1 · 联合校准{label} · 种子 {seed}", 3.99, 16, "mix-hot")
            for seed in (1729, 2191, 3727)
            for scope, label in (("full", "全长"), ("suffix", "后段"))
        )
        for case, label, target, expected, alternate in (*fixed, *confirmations, *baselines):
            folder = run / "validation"
            if case != "systor-period-sample-post-development":
                folder /= "full-length-btreplay"
            folder /= case
            if replay_root is not None and not folder.is_dir():
                folder = replay_root / case
            row = {"label": label, "reference": target, "expected": expected}
            try:
                report = json.loads((folder / "result.json").read_bytes())
            except (OSError, ValueError):
                completed = 0
                for path in folder.glob("*.log"):
                    try:
                        with path.open("rb") as stream:
                            stream.seek(max(0, path.stat().st_size - 8192))
                            completed += b"MEASURED_BTREPLAY_NS " in stream.read()
                    except OSError:
                        continue
                row["completed"] = completed
                rows.append(row)
                continue
            row["completed"] = sum(map(len, report["reports"].values()))
            comparisons = report["comparisons"]
            row["records"] = report["replay_records"]
            generated = comparisons["generated"]["internal_completion"]
            row["aio"] = 100 * generated["iops_relative_error"]
            if alternate:
                generated = comparisons[alternate]["internal_completion"]
                row["alternate_aio"] = 100 * generated["iops_relative_error"]
            errors = generated["paired_absolute_iops_relative_errors"]
            row["passes"] = sum(100 * error <= target for error in errors)
            row["rounds"] = len(errors)
            row["paired_median"] = 100 * median(errors) if errors else None
            if "real-control" in comparisons:
                control = comparisons["real-control"]["internal_completion"]
                row["control"] = 100 * control["iops_relative_error"]
                control_errors = control["paired_absolute_iops_relative_errors"]
                row["control_paired_median"] = 100 * median(control_errors) if control_errors else None
            rows.append(row)
        return json.dumps(rows).encode("utf8")

    def systems_results():
        results = json.loads((run / "systems.json").read_bytes())
        for folder in (run / "systems").glob("*-log-iat"):
            row = results.get(folder.name, {})
            if "arrival_mmd" in row:
                continue
            try:
                arrivals = {
                    label: json.loads((folder / f"arrival-mmd-{label}.json").read_bytes())["mmd_mean"]
                    for label in ("absolute", "log-iat")
                }
            except (OSError, ValueError, KeyError):
                continue
            results[folder.name] = {**row, "arrival_mmd": arrivals}
        for path in (run / "validation" / "matched-cuda-arrival").glob("*-absolute.json"):
            dataset = path.name.removesuffix("-absolute.json")
            key = f"{dataset}-adapted-absolute-cuda"
            row = results.get(key, {})
            if "arrival_mmd" in row:
                continue
            comparison = run / "systems" / f"{dataset}-adapted-log-iat" / "arrival-mmd-log-iat.json"
            try:
                arrivals = {
                    "absolute": json.loads(path.read_bytes())["mmd_mean"],
                    "log-iat": json.loads(comparison.read_bytes())["mmd_mean"],
                }
            except (OSError, ValueError, KeyError):
                continue
            results[key] = {**row, "arrival_mmd": arrivals}
        return json.dumps(results).encode("utf8")

    def llgan_status():
        snapshot = json.loads((run / "status.json").read_bytes())
        for case in snapshot["cases"]:
            if case["state"] != "failed":
                continue
            key = case["id"]
            try:
                score = json.loads((run / "scores" / f"{key}.json").read_bytes())
                artifact = json.loads((run / "training" / key / "result.json").read_bytes())
                if artifact["config"] != score["config"]:
                    continue
                metrics = {name: score[name] for name in (
                    "mmd_mean", "mmd2_repeat_range", "write_fraction_abs_error_pp")}
            except (OSError, ValueError, KeyError):
                continue
            case.update(state="scored", metrics=metrics, history=artifact["history"],
                        execution_device=artifact["config"]["device"])
            case["recovered_error"] = case.pop("error", None)
        return json.dumps(snapshot).encode("utf8")

    def ppgan_evidence():
        audit = run / "paper-audit"
        fixed, diagnostics = [], []
        for path in sorted(audit.glob("*-common-references-evaluation.json")):
            case = path.name.removesuffix("-common-references-evaluation.json")
            volume = case.split("-", 1)[0]
            table_path = audit / "additional-16" / case / "table1.json"
            try:
                result = json.loads(path.read_bytes())["workloads"][volume]
                table = json.loads(table_path.read_bytes())
                fixed.append(dict(case=case, volume=volume, real=result["real"]["write_fraction"],
                                  generated=result["generated"]["write_fraction"],
                                  gray_error=table["generated"]["mean_absolute_relative_error"]["gray_levels"],
                                  ks=result["positive_write_cdf"]["ks_log_counts"],
                                  sist=result["sist_real_generated"][volume]["normalized"],
                                  closest=result["same_workload_closest_to_real"]))
            except (OSError, ValueError, KeyError):
                continue
        for path in sorted(audit.glob("*-64g-fixed-test/result.json")):
            try:
                result = json.loads(path.read_bytes())
                diagnostics.extend(dict(case=path.parent.name.removesuffix("-64g-fixed-test"),
                                        profile=result["generated_address_profile"],
                                        window=index + 1, real=row["real"], generated=row["generated"])
                                   for index, row in enumerate(result["results"], result["sample_offset_zero_based"]))
            except (OSError, ValueError, KeyError):
                continue
        screens = []
        for path in sorted((audit / "cache-screen").glob("*.json")):
            try:
                screens.append(json.loads(path.read_bytes()))
            except (OSError, ValueError):
                continue
        comparisons = []
        paired = [(path, None, "开发") for path in sorted(
            audit.glob("wdev_0-seed2718-train-joint-*-dev/result.json"))]
        for split, label in (("dev", "开发"), ("test", "已用测试")):
            paired.append((audit / f"wdev_0-seed2718-per-address-{split}/result.json",
                           "逐地址块校准＋联合模板", label))
        for key, label in (("direct-uniform", "直接生成＋均匀解码"),
                           ("calibrated-joint", "计数校准＋联合模板")):
            paired.append((audit / f"wdev_0-address-profile-one-{key}-dev/result.json",
                           f"地址分布权重 1.0 · {label}", "开发"))
        paired.append((audit / "wdev_0-address-profile-one-calibrated-joint-test/result.json",
                       "地址分布权重 1.0 · 计数校准＋联合模板", "已用测试"))
        for path, name, split in paired:
            try:
                experiment = json.loads(path.read_bytes())
                offset = experiment["sample_offset_zero_based"]
                for i, row in enumerate(experiment["results"], offset + 1):
                    comparisons.append(dict(name=name or experiment["generated_address_profile"], split=split,
                        seed=1729 if path.parent.name.startswith("wdev_0-address-profile-one-") else 2718,
                        window=i, real=row["real"], generated=row["generated"]))
            except (OSError, ValueError, KeyError):
                continue
        bands = audit / "wdev_0-8mb-seed2718-calibrated-joint-gap-bands-full-test/result.json"
        control = audit / "wdev_0-8mb-keep-histogram-seed2718-calibrated-joint-full-test/result.json"
        try:
            tests = json.loads(control.read_bytes())["results"]
            for key, record in json.loads(bands.read_bytes())["replays"].items():
                i = int(key.rsplit("-", 1)[1])
                for label, metric in (("联合模板", "native"), ("联合模板＋短间隔校准", "decoded")):
                    comparisons.append(dict(name=label, split="已用测试", window=i,
                        real=tests[i-3]["real"], generated=record[metric]))
        except (OSError, ValueError, KeyError):
            pass
        try:
            original = json.loads((audit / "wdev_0-seed2718-per-address-dev/result.json").read_bytes())["results"]
            result = json.loads((audit / "wdev_0-seed2718-per-address-gap-dev/result.json").read_bytes())
            for key, row in result["replays"].items():
                i = int(key.rsplit("-", 1)[1])
                comparisons.append(dict(name="逐地址块＋联合模板＋短间隔", split="开发", window=i,
                                        generated=row["decoded"], real=original[i-1]["real"]))
        except (OSError, ValueError, KeyError):
            pass
        bounds = []
        for path in sorted(audit.glob("wdev_0-real-grid-uniform-all-windows*.json")):
            try:
                sample = json.loads(path.read_bytes())
                for alignment in (512, 4096):
                    rows = [r for r in sample["runs"] if r["align"] == alignment]
                    if rows:
                        bounds.append(dict(size=sample["request_bytes"], align=alignment, state=sample["state"],
                            upper=max(r["max_upper"] for r in rows), count=sum(r["windows"] for r in rows),
                            reaching=sum(r["reaching_target"] for r in rows)))
            except (OSError, ValueError, KeyError):
                continue
        return json.dumps(dict(fixed=fixed, diagnostics=diagnostics, screens=screens,
                               comparisons=comparisons, bounds=bounds)).encode("utf8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request_path = urlsplit(self.path).path
            if request_path == "/api/address-rotation":
                content, content_type = rotation_results(), "application/json; charset=utf-8"
            elif request_path == "/api/full-length-replay":
                content, content_type = long_replay_results(), "application/json; charset=utf-8"
            elif not llgan and request_path == "/api/ppgan-evidence":
                content, content_type = ppgan_evidence(), "application/json; charset=utf-8"
            elif not llgan and request_path in {"/api/status", "/api/gpu"}:
                try:
                    content, content_type = ppgan_telemetry(request_path), "application/json; charset=utf-8"
                except (OSError, ValueError):
                    self.send_error(503, "Experiment status is temporarily unavailable")
                    return
            elif llgan and request_path in {"/api/systems", "/api/status"}:
                try:
                    content = systems_results() if request_path == "/api/systems" else llgan_status()
                    content_type = "application/json; charset=utf-8"
                except (OSError, ValueError):
                    self.send_error(503, "Experiment status is temporarily unavailable")
                    return
            else:
                resource = routes.get(request_path)
                if resource is None:
                    self.send_error(404)
                    return
                path, content_type = resource
                try:
                    content = path.read_bytes()
                except OSError:
                    self.send_error(503, "Experiment status is temporarily unavailable")
                    return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--page", type=Path)
    parser.add_argument("--replay-root", type=Path, help="Additional directory containing live replay cases")
    args = parser.parse_args()
    serve(args.run, args.port, args.page, args.replay_root)
