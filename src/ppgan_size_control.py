"""Replay saved MQSim requests with a common 4 KiB payload size."""
import argparse
import json
from pathlib import Path

import numpy as np

from ppgan_mqsim import run_trace


def run(args):
    results = {}
    for item in args.replays:
        name, directory = item.split("=", 1)
        source = Path(directory)
        original = json.loads((source / "result.json").read_text())
        rows = np.loadtxt(source / "requests.trace", dtype=np.int64, ndmin=2)
        clock, device, sector, _, code = rows.T
        if (len(rows) != original["issued_requests"] or np.any(device) or not np.isin(code, (0, 1)).all()
                or np.any(np.diff(clock) < 0) or name in results):
            raise ValueError(f"unexpected MQSim request file: {source}")
        aligned_sector = sector // 8 * 8 if args.align_4k else sector
        trace = (clock / 1e9, 1 - code, aligned_sector * 512, np.full(len(rows), 4096),
                 original["requests_before_limit"])
        target = args.output / name
        result = run_trace(trace, args.mqsim, target, original["initial_occupancy_pct"], original["raw_capacity_gib"],
                           args.timeout, .999, False)
        emitted = np.loadtxt(target / "requests.trace", dtype=np.int64, ndmin=2)
        if (not np.array_equal(emitted[:, [0, 1, 4]], rows[:, [0, 1, 4]])
                or not np.array_equal(emitted[:, 2], aligned_sector) or not np.all(emitted[:, 3] == 8)):
            raise ValueError(f"fixed-size control changed other request fields: {source}")
        results[name] = {"source": str(source), "native": original, "fixed_4k": result}
        if args.align_4k:
            results[name]["aligned_requests"] = int(np.count_nonzero(aligned_sector != sector))
        print(json.dumps({name: results[name]}), flush=True)
    (args.output / "result.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mqsim", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--align-4k", action="store_true",
                        help="Also round each starting sector down to a 4 KiB boundary")
    parser.add_argument("replays", nargs="+", metavar="NAME=DIRECTORY")
    run(parser.parse_args())
