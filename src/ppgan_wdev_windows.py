"""Replay six prespecified, nonoverlapping windows of the held-out wdev_0 days."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ppgan import msr
from ppgan_mqsim import real_window, run_trace


def run(source, simulator, output, timeout):
    raw = msr(source)
    output.mkdir(parents=True, exist_ok=False)
    report = {"source": str(source), "simulator": str(simulator), "slot_seconds": 150,
              "capacity_gib": 512, "initial_occupancy_pct": 100, "windows": []}
    for day in (5, 6):
        for start in (0, 192, 384):
            window = f"day{day + 1}-slots{start}-{start + 192}"
            time, op, address, size, total = real_window(raw, day, start, 192, 150, None, 0)
            outputs = {}
            for label, length in (("fixed", np.full_like(size, 4096)), ("native", size)):
                dest = output / window / label
                result = run_trace((time, op, address, length, total), simulator, dest,
                                   100, 512, timeout, .999, False)
                outputs[label] = {"directory": dest.relative_to(output).as_posix(),
                                  "requests_sha256": hashlib.sha256((dest / "requests.trace").read_bytes()).hexdigest(),
                                  "result": result}
            fixed, native = (np.loadtxt(output / window / label / "requests.trace", dtype=np.int64, ndmin=2)
                             for label in ("fixed", "native"))
            if not np.array_equal(fixed[:, [0, 1, 2, 4]], native[:, [0, 1, 2, 4]]):
                raise ValueError(f"fixed size changed other request fields: {window}")
            row = {"window": window, "day_zero_based": day, "slot_start": start, "slot_stop": start + 192,
                   "outputs": outputs}
            report["windows"].append(row)
            (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "mqsim", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    run(args.input, args.mqsim, args.output, args.timeout)
