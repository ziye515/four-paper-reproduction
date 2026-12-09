"""Measure paired-write residency at several gaps under the existing MQSim protocol."""
import argparse
import time
from pathlib import Path

import numpy as np

from ppgan_mqsim import run_trace


def main(root):
    import sys
    sys.path.insert(0, str(root / "source"))
    from run_ppgan_parallel import available_ram, publish
    output = root / "paper-audit" / "wdev-cache-residency"
    output.mkdir(exist_ok=True)
    simulator = root.parent / "deps/MQSim-dense-precondition"
    results = []
    for gap_us in (10, 1000, 100000, 2000000):
        # Each trial uses a fresh page. A third write probes retention after the second.
        phase = np.array([0, gap_us, 2 * gap_us]) / 1e6
        times = (np.arange(48)[:, None] * 7 + phase).ravel()
        address = np.repeat((np.arange(48) + 1) * 8192, 3)
        events = (times, np.ones(len(times), dtype=int), address,
                  np.full(len(times), 4096), len(times))
        while available_ram() < 3700:
            time.sleep(5)
        directory = output / str(gap_us)
        result = run_trace(events, simulator, directory, 100, 512, 480, 1,
                           (directory / "result.json").exists())
        if not result["accepted"]:
            raise RuntimeError("incomplete probe")
        results.append(dict(gap_us=gap_us, writes=result["tested_write_pages"],
                            hits=result["write_hits"], rate=result["write_hit_ratio"],
                            p99_us=result["device_response_time_us_p50_p90_p99"][2]))
        publish(output / "summary.json", dict(rows=results, pairs_per_page=2, writes_per_page=3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
