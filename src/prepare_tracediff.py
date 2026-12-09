"""Adapt Cambridge MSR volumes to the author TraceDiff preprocessing CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


def prepare(args):
    frame = pd.read_csv(args.input, header=None, usecols=[0, 3, 4, 5],
                        dtype={0: "int64", 3: "category", 4: "int64", 5: "int64"})
    if not frame[3].isin(["Read", "Write"]).all() or (frame[4] < 0).any() or (frame[5] <= 0).any():
        raise ValueError("invalid Cambridge MSR record")
    frame = frame.sort_values(0, kind="stable")
    source_count = len(frame)
    segment_size = 2500
    n_segments = len(frame) // segment_size
    chosen = np.linspace(0, n_segments - 1, min(n_segments, args.segments), dtype=np.int64)
    rows = frame.iloc[(chosen[:, None] * segment_size + np.arange(segment_size)).ravel()].copy()
    rows[0] -= rows[0].iloc[0]
    rows[3] = (rows[3] == "Write").astype(np.int8)
    rows[6] = rows[4] + rows[5]
    digest = hashlib.sha256()
    with args.input.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    args.output.mkdir(parents=True, exist_ok=False)
    raw = args.output / "selected.csv"
    rows.to_csv(raw, header=False, index=False)
    report = {"source": str(args.input.resolve()), "source_sha256": digest.hexdigest(), "source_rows": source_count,
              "source_segments": n_segments, "selected_segments": chosen.tolist(),
              "time_unit": "rebased FILETIME tick (100 ns)", "address_and_size_unit": "byte",
              "end": "start + size", "preprocessor": str(args.upstream.resolve())}
    (args.output / "input.json").write_text(json.dumps(report, indent=2) + "\n")
    subprocess.run(
        [sys.executable, str(args.upstream / "scripts" / "prepare_trace.py"), "--input", str(raw),
         "--output_dir", str(args.output / "segments"), "--segment_size", str(segment_size)],
        check=True,
    )
    if args.train_only_scale:
        fitted_scales(args.output)


def fitted_scales(root):
    stats_path = root / "normalization_stats.json"
    stats = json.loads(stats_path.read_text())
    parts = (root / "train_idx.txt").read_text().splitlines()
    training = np.stack([np.loadtxt(root / row.split()[0], delimiter=",") for row in parts])
    timestamps, starts, sizes, ends = (training[:, :, col] for col in (0, 2, 3, 4))
    dt = np.maximum(np.diff(timestamps, axis=1), 0)
    log_dt = np.log1p(dt)
    stats.update(max_time=float(dt.max()) or 1.0,
                 max_capacity=float(max(starts.max(), ends.max())) or 1.0,
                 max_size=float(sizes.max()) or 1.0,
                 mean_log_time=float(log_dt.mean()),
                 std_log_time=float(log_dt.std()) or 1.0,
                 mean_log_start=float(np.log1p(starts).mean()),
                 std_log_start=float(np.log1p(starts).std()) or 1.0,
                 mean_log_size=float(np.log1p(sizes).mean()),
                 std_log_size=float(np.log1p(sizes).std()) or 1.0,
                 fitted_on="train_idx only; max_time is the largest within-segment inter-arrival time")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--segments", type=int, default=180)
    p.add_argument("--train-only-scale", action="store_true")
    args = p.parse_args()
    if args.segments < 30:
        p.error("at least 30 segments needed to stratify into all three splits")
    prepare(args)
