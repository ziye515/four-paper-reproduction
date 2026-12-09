"""Compare sustained write rows in candidate volumes with PPGAN Figures 6–8."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# Approximate row coordinates read from the real panels in the paper.
PAPER_ROWS = {
    "usr": (10, 25, 56, 72),
    "proj": (18, 69, 78, 82),
    "wdev": (21, 110),
    "hm": (24, 55, 74, 86, 91),
    "TC1": (40, 46, 51, 55, 78, 99, 117),
    "TC2": (12, 57, 77, 81, 86, 91),
}


def block_requests(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            yield data["t"], data["op"] == 1, data["lba"], data["size"]
        return
    for frame in pd.read_csv(path, header=None, usecols=[0, 3, 4, 5], chunksize=250_000):
        ticks = frame[0].to_numpy()
        yield ticks // 10_000_000, frame[3].to_numpy() == "Write", frame[4].to_numpy(), frame[5].to_numpy()


def summarize(path, workload):
    grids = {}
    first_time = None
    daily_requests = {}
    for timestamp, write, offset, length in block_requests(path):
        if first_time is None:
            first_time = int(timestamp.min())
        calendar = (timestamp // 86400).astype(np.int64)
        for day in np.unique(calendar):
            mask = calendar == day
            row = daily_requests.setdefault(int(day), [0, 0])
            row[0] += int(mask.sum())
            row[1] += int(write[mask].sum())
        for chunk_bytes in (8_000_000, 8 * 2**20):
            rows = offset[write] // chunk_bytes
            valid = rows < 128
            for alignment, start in (("day", first_time // 86400 * 86400), ("trace-start", first_time)):
                slots = ((timestamp[write][valid] - start) // 150).astype(np.int64)
                inside = (slots >= 0) & (slots < 10 * 576)
                grid = grids.setdefault((chunk_bytes, alignment), np.zeros((128, 10 * 576), dtype=np.int64))
                np.add.at(grid, (rows[valid][inside], slots[inside]), 1)
    alternatives = []
    expected = PAPER_ROWS[workload]
    for (chunk_bytes, alignment), grid in grids.items():
        for day in range(10):
            counts = grid[:, day * 576:(day + 1) * 576]
            active = counts > 0
            if not active.any():
                continue
            # Slide 128 displayed slots within a day, one 150-second slot at a time.
            prefix = np.pad(active.cumsum(axis=1), ((0, 0), (1, 0)))
            occupancy = (prefix[:, 128:] - prefix[:, :-128]) / 128
            near_expected = np.stack([occupancy[max(0, row - 1):row + 2].max(axis=0) for row in expected])
            expected_strength = near_expected.mean(axis=0)
            other = np.ones(128, dtype=bool)
            for row in expected:
                other[max(0, row - 1):row + 2] = False
            contrast = expected_strength - np.sort(occupancy[other], axis=0)[-len(expected):].mean(axis=0)
            start = int(contrast.argmax())
            occupancy = occupancy[:, start]
            leading = np.argsort(-occupancy, kind="stable")[:10]
            alternatives.append(dict(
                chunk_bytes=chunk_bytes, alignment=alignment, day=day, start_slot=start,
                contrast=float(contrast[start]), expected_strength=float(expected_strength[start]),
                leading_rows=[(int(row), float(occupancy[row])) for row in leading],
            ))
    alternatives.sort(key=lambda row: row["contrast"], reverse=True)
    return dict(path=str(path), workload=workload, expected_rows=expected, first_time=first_time,
                daily_requests=daily_requests, top_windows=alternatives[:8])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=PAPER_ROWS)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    for candidate in args.paths:
        print(json.dumps(summarize(candidate, args.workload)), flush=True)
