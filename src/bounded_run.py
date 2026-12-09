"""Run one worker in a separate group, with a hard budget and survivor audit."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def targets(group, leader_identity):
    snapshot = subprocess.check_output(["ps", "-axo", "pid=,ppid=,pgid=,stat="], text=True)
    rows = [(int(pid), int(ppid), int(pgid), stat) for pid, ppid, pgid, stat in
            (line.split() for line in snapshot.splitlines() if line.strip())]
    targets = {pid for pid, _, pgid, state in rows if pgid == group and not state.startswith("Z")}
    for row in rows:
        if row[1] == group and row[0] != leader_identity and not row[3].startswith("Z"):
            targets.add(row[0])
    return targets


def bounded(argv, cap, log=None):
    started = time.monotonic()
    with subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT if log else None,
                          start_new_session=True) as child:
        switched = []

        def interrupted(signum, frame):
            raise InterruptedError(signum)

        try:
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                switched.append((sig, signal.signal(sig, interrupted)))
        except ValueError:  # caller may be a thread
            pass

        def clean():
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
                if not targets(child.pid, os.getpid()):
                    return
            raise RuntimeError(f"process group {child.pid} still has live members")

        try:
            return child.wait(timeout=max(0, cap - (time.monotonic()-started)))
        except subprocess.TimeoutExpired:
            clean()
            print(f"timeout after {cap}s; group {child.pid} has no live descendants", file=sys.stderr)
            return 124
        except InterruptedError as cause:
            clean()
            print(f"interrupted; group {child.pid} has no live descendants", file=sys.stderr)
            return 128+cause.args[0]
        finally:
            for sig, prev in switched:
                signal.signal(sig, prev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not argv or not 0 < args.seconds <= 120:
        parser.error("provide a command and a positive wall limit <= 120 seconds")
    if args.log:
        with args.log.open("x") as f:
            raise SystemExit(bounded(argv, args.seconds, f))
    raise SystemExit(bounded(argv, args.seconds))
