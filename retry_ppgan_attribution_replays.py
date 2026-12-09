"""Repeat failed MQSim runs from their exact serialized inputs."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import time
import fcntl

from run_ppgan_parallel import available_ram, publish, read_json


def repeat(root):
    sim = root / "mqsim-dense/MQSim"
    output = root / "exact-retries.json"
    results = read_json(output, {})
    for key, row in read_json(root / "replays.json", {}).items():
        if row["state"] != "failed" or key in results:
            continue
        source = root / "replays" / key
        destination = root / "exact-retries" / key
        files = ("requests.trace", "ssd.xml", "workload.xml")
        if not all((source / name).is_file() for name in files):
            continue
        destination.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in files:
            shutil.copyfile(source / name, destination / name)
            hashes[name] = hashlib.sha256((destination / name).read_bytes()).hexdigest()
        for name in ("write-pages.bin", "nvme-completions.bin", "write-capacity-evictions.bin",
                     "write-flash-removals.bin", "workload_scenario_1.xml"):
            (destination / name).unlink(missing_ok=True)
        with (root / "replay.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            while available_ram() < 3450:
                time.sleep(2)
            log = destination / "mqsim.log"
            with log.open("wb") as stream:
                try:
                    process = subprocess.run([str(sim), "-i", "ssd.xml", "-w", "workload.xml"], cwd=destination,
                                             stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                             timeout=480)
                    code = process.returncode
                except subprocess.TimeoutExpired:
                    code = "timeout"
        lines = [line for line in log.read_text(errors="replace").splitlines() if line.strip()]
        results[key] = dict(exit=code, trace_and_config_sha256=hashes, log=str(log),
                            log_tail=lines[-4:], previous_error=row.get("error"))
        publish(output, results)
        print(key, code, lines[-1:] or "", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    repeat(parser.parse_args().root.resolve())
