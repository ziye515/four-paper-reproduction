"""Run the CPU reproduction and both device replay panels with one wall-clock budget on Windows."""
import argparse
import math
from pathlib import Path
import subprocess
import sys
import time

from llgan_150 import CASES, HERE, save


def wsl_path(path):
    path = path.resolve()
    if len(path.drive) != 2 or path.drive[1] != ":":
        raise ValueError(f"expected a WSL-mounted drive for {path}")
    return f"/mnt/{path.drive[0].lower()}/" + "/".join(path.parts[1:])


def main(args):
    if args.out.exists() or not args.runs.is_dir():
        raise ValueError("provide a fresh output directory and the existing model archive")
    started = time.monotonic()
    deadline = started + args.minutes * 60
    durations = {}

    def run(label, cmd):
        left = deadline - time.monotonic()
        if left < 5:
            raise TimeoutError("study budget exhausted")
        tick = time.monotonic()
        process = subprocess.Popen(cmd)
        try:
            status = process.wait(timeout=left)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False)
            raise
        if status:
            raise subprocess.CalledProcessError(status, cmd)
        durations[label] = round(time.monotonic() - tick, 2)
        save(args.out / "study-timing.json", dict(seconds=time.monotonic()-started, stages=durations))

    shared = ["--out", str(args.out), "--runs", str(args.runs)]
    run("archive-and-cleaning", [sys.executable, "-Bu", str(HERE / "llgan_150.py"), *shared,
                                 "--minutes", str(min(100, args.minutes))])
    for stage in ("train", "evaluate", "coverage", "baselines", "kernel"):
        run(stage, [sys.executable, "-Bu", str(HERE / "llgan_150_candidate.py"), *shared,
                    "--stage", stage])
    for mode in ("existing", "cpu100"):
        minutes = math.floor((deadline - time.monotonic() - 6) / 60)
        if minutes < 1:
            raise TimeoutError("budget exhausted before replay")
        evidence = f"/var/lib/llgan/validation/{args.out.name}-{mode}"
        run(mode + "-replay", ["wsl", "-d", args.distro, "-u", "root", "--cd", "/", "--exec",
            "timeout", "--signal=INT", "--kill-after=5s", f"{minutes}m", "bash",
            wsl_path(HERE / "replay_llgan_150.sh"), wsl_path(HERE), wsl_path(args.runs),
            wsl_path(args.out), evidence, str(minutes), mode])
    for name in CASES:
        for file in ("audit.json", "candidate.json", "coverage.json", "cpu100-architecture.json", "kernel.json",
                     "replay.json", "candidate-replay.json"):
            if not (args.out / name / file).is_file():
                raise FileNotFoundError(args.out / name / file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--minutes", type=int, default=150, choices=range(1, 151), metavar="1..150")
    parser.add_argument("--distro", default="LLGAN-Replay-22.04")
    main(parser.parse_args())
