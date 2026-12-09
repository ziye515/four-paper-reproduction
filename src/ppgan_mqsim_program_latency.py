"""Measure write-cache sensitivity to NAND program latency on identical trace files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(baseline, simulator, output, factor, timeout):
    output.mkdir(parents=True, exist_ok=False)
    for name in ("requests.trace", "workload.xml"):
        shutil.copyfile(baseline / name, output / name)
    device = ET.parse(baseline / "ssd.xml")
    program_ns = {}
    for suffix in ("LSB", "CSB", "MSB"):
        name = f"Page_Program_Latency_{suffix}"
        element = device.find(f".//Flash_Parameter_Set/{name}")
        program_ns[name] = int(element.text) * factor
        element.text = str(program_ns[name])
    device.write(output / "ssd.xml", encoding="us-ascii", xml_declaration=True)
    command = [str(simulator), "-i", "ssd.xml", "-w", "workload.xml"]
    with (output / "mqsim.log").open("wb") as log:
        subprocess.run(command, cwd=output, stdin=subprocess.DEVNULL, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=timeout)
    report = (output / "mqsim.log").read_text(errors="replace")
    hits, pages = map(int, re.findall(r"^MEASURED_WRITE_CACHE (\d+) (\d+)$", report, re.M)[0])
    evictions, removals = map(int, re.findall(r"^MEASURED_WRITE_CACHE_REMOVALS (\d+) (\d+)$", report, re.M)[0])
    completion = np.fromfile(output / "nvme-completions.bin", dtype="<u8").reshape(-1, 2)
    trace_hash = digest(output / "requests.trace")
    prior = json.loads((baseline / "result.json").read_text())
    if "Simulation complete" not in report or len(completion) != prior["issued_requests"]:
        raise ValueError(f"incomplete replay in {output}")
    if trace_hash != digest(baseline / "requests.trace"):
        raise ValueError(f"trace differs in {output}")
    if factor == 1 and (digest(output / "nvme-completions.bin") != digest(baseline / "nvme-completions.bin")
                        or hits != prior["write_hits"] or pages != prior["tested_write_pages"]):
        raise ValueError(f"baseline diverged in {output}")
    result = {"command": command, "baseline": str(baseline), "factor": factor, "program_latency_ns": program_ns,
              "simulator_sha256": digest(simulator), "requests_sha256": trace_hash, "completed": len(completion),
              "write_cache_hits": hits, "write_pages": pages, "write_cache_hit_rate": hits / pages,
              "capacity_evictions": evictions, "flash_completion_removals": removals,
              "host_latency_us_p50_p90_p99": np.quantile(completion[:, 1] / 1000, [.5, .9, .99]).tolist()}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "simulator", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--factors", nargs="+", type=int, default=[1, 10, 100])
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if min(args.factors) <= 0 or len(set(args.factors)) != len(args.factors):
        parser.error("factors must be positive and unique")
    for factor in args.factors:
        result = replay(args.baseline, args.simulator, args.output / f"program-{factor}x", factor, args.timeout)
        print(json.dumps(result), flush=True)
