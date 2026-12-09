"""Launch author TraceDiff on prepared Cambridge segments and keep staged logs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from run_matrix import dump_json

ROOT = Path(__file__).resolve().parent


def run(args):
    cfg = json.loads(args.config.read_text())
    upstream = ROOT / "external" / "TraceDiff"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
    if commit != cfg["upstream_commit"]:
        raise ValueError(f"unexpected TraceDiff commit: {commit}")
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    cases = args.workload or cfg["workloads"]
    for workload in cases:
        directory = args.root / workload
        data = directory / "data"
        train_dir = directory / "full-context" / "train"
        run_dir = directory / ("device-ddim" if args.generate_only else "full-context")
        if args.generate_only and not (train_dir / "best_model.pth").is_file():
            raise ValueError(f"missing completed training checkpoint for {workload}")
        run_dir.mkdir(exist_ok=False)
        commands = {
            "train": [sys.executable, "-m", "Trace.DiffusionModels.train_structured_diffusion",
                      "--data_root", str(data), "--save_dir", str(run_dir / "train")],
            "generate": [sys.executable, "-m", "Trace.DiffusionModels.generate_structured_diffusion",
                         "--data_root", str(data), "--save_dir", str(run_dir / "generate"),
                         "--resume", str(train_dir / "best_model.pth")],
            "evaluate": [sys.executable, str(ROOT / "src" / "tracediff_evaluate.py"), str(data),
                         str(run_dir / "generate")],
        }
        for name in ("train", "generate"):
            for key, value in cfg[name].items():
                commands[name] += [f"--{key}", str(value)]
        if args.generate_only:
            del commands["train"]
        status = {"commit": commit, "commands": commands}
        for name, command in commands.items():
            with (run_dir / f"{name}.log").open("xb") as log:
                child = subprocess.Popen(command, cwd=upstream, env=env, stdout=log, stderr=subprocess.STDOUT)
                status[name] = {"pid": child.pid, "state": "running"}
                dump_json(run_dir / "status.json", status)
                print(workload, name, child.pid, flush=True)
                result = child.wait()
            status[name] = {"state": "done" if result == 0 else "failed", "exit_code": result}
            dump_json(run_dir / "status.json", status)
            if result:
                return result
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=lambda path: Path(path).resolve())
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "tracediff_author.json")
    p.add_argument("--workload", action="append")
    p.add_argument("--generate-only", action="store_true")
    raise SystemExit(run(p.parse_args()))
