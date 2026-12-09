"""Run a configured experiment sequentially and retain argv, status and logs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def dump_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    pending.replace(path)


def run(config_path, run_root, keep_going, extra_arguments=()):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_root / "matrix.json")
    env = dict(os.environ, PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    status = {}
    for case in config["cases"]:
        name = case["name"]
        if Path(name).name != name or name in status:
            raise ValueError(f"Invalid or duplicate case name: {name}")
        source = (ROOT / "src" / case.get("script", config.get("script", ""))).resolve()
        out = run_root / name
        arguments = [*config.get("arguments", []), *case["arguments"], *extra_arguments]
        command = [sys.executable, str(source), *arguments, "--output", str(out)]
        log = run_root / f"{name}.log"
        status[name] = {"state": "running", "argv": command,
                        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                        "log": log.name, "pid": None}
        began = time.monotonic()
        with log.open("xb") as stream:
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            status[name]["pid"] = proc.pid
            dump_json(run_root / "status.json", status)
            print(f"{name} PID {proc.pid} {log}", flush=True)
            rc = proc.wait()
        status[name].update(state="done" if rc == 0 else "failed", exit_code=rc,
                            wall_seconds=time.monotonic() - began)
        dump_json(run_root / "status.json", status)
        if rc and not keep_going:
            return rc
    return int(any(case["exit_code"] for case in status.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--input-override", type=Path)
    args = parser.parse_args()
    extra = ("--input", str(args.input_override.resolve())) if args.input_override else ()
    raise SystemExit(run(args.config, args.run_root.resolve(), args.keep_going, extra))
