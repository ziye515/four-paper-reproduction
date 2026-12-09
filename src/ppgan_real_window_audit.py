"""Measure how real trace preprocessing and random windows affect Tables 1 and 2."""
import argparse
import json
from pathlib import Path

import numpy as np

from ppgan_heatmap_rows import block_requests
from ppgan_table1 import REFERENCE


CHUNKS = 2048
DAY_SLOTS = 576
WINDOW = 256
SLOT_SECONDS = 150
BLOCK_BYTES = 4096


def window_sum(values):
    cumulative = np.r_[0, values.cumsum()]
    return cumulative[WINDOW:] - cumulative[:-WINDOW]


def full_span_chunk_bytes(path):
    stop = max(int((offsets + sizes).max())
               for _, _, offsets, sizes in block_requests(path) if len(offsets))
    return max(BLOCK_BYTES, -(-stop // (CHUNKS * BLOCK_BYTES)) * BLOCK_BYTES)


def audit(workload, path, chunk_bytes, repeats, seed, block_weighted=False):
    first_time = None
    raw = np.zeros((7, 2, DAY_SLOTS), dtype=np.int64)
    raw_blocks = np.zeros_like(raw)
    # Each row is a difference array along the address axis.
    events = np.zeros((7, 2, CHUNKS + 1, DAY_SLOTS), dtype=np.int32)
    kept_requests = 0
    total_requests = 0
    for timestamps, write, offsets, sizes in block_requests(path):
        if first_time is None:
            first_time = int(timestamps.min())
        relative_slots = ((timestamps - first_time) // SLOT_SECONDS).astype(np.int64)
        valid_time = (relative_slots >= 0) & (relative_slots < 7 * DAY_SLOTS)
        days, slots = np.divmod(relative_slots[valid_time], DAY_SLOTS)
        operations = write[valid_time].astype(np.intp)
        np.add.at(raw, (days, operations, slots), 1)
        start = offsets[valid_time]
        end = start + sizes[valid_time] - 1
        block_count = end // BLOCK_BYTES - start // BLOCK_BYTES + 1
        np.add.at(raw_blocks, (days, operations, slots), block_count)
        first = start // chunk_bytes
        last = end // chunk_bytes
        in_range = first < CHUNKS
        index = days[in_range], operations[in_range]
        first, last, slot = first[in_range], last[in_range], slots[in_range]
        stop = np.minimum(last + 1, CHUNKS)
        if block_weighted:
            # Interior chunks receive their full complement of 4 KiB blocks.
            # Subtract the unused edges from the first and last chunk.
            blocks_per_chunk = chunk_bytes // BLOCK_BYTES
            front = start[in_range] // BLOCK_BYTES % blocks_per_chunk
            back = blocks_per_chunk - 1 - end[in_range] // BLOCK_BYTES % blocks_per_chunk
            np.add.at(events, (*index, first, slot), blocks_per_chunk - front)
            np.add.at(events, (*index, first + 1, slot), front)
            final = last < CHUNKS
            np.add.at(events, (index[0][final], index[1][final], last[final], slot[final]), -back[final])
            np.add.at(events, (*index, stop, slot), np.where(final, back, 0) - blocks_per_chunk)
        else:
            np.add.at(events, (*index, first, slot), 1)
            np.add.at(events, (*index, stop, slot), -1)
        kept_requests += int(in_range.sum())
        total_requests += len(days)
    if not total_requests:
        raise ValueError(f"empty input: {path}")
    np.cumsum(events, axis=2, dtype=np.int32, out=events)
    access = events[:, :, :CHUNKS]
    cap = float(np.log1p(access[:5].max()))
    cells = CHUNKS * WINDOW
    tables = {"raw_requests": [], "4k_blocks": [], "chunk_accesses": [],
              "count_moments": [], "gray_moments": []}
    for request_day, block_day, grid in zip(raw, raw_blocks, access):
        tables["raw_requests"].append([window_sum(x) for x in request_day])
        tables["4k_blocks"].append([window_sum(x) for x in block_day])
        tables["chunk_accesses"].append([window_sum(x) for x in grid.sum(axis=1)])
        write_grid = grid[1].astype(np.float64)
        gray_grid = np.clip(np.rint(np.log1p(write_grid) / cap * 255), 0, 255) if cap else write_grid
        for key, matrix in (("count_moments", write_grid), ("gray_moments", gray_grid)):
            means = window_sum(matrix.sum(axis=0)) / cells
            second = window_sum(np.einsum("ij,ij->j", matrix, matrix)) / cells
            tables[key].append([means, np.sqrt(np.maximum(second - means**2, 0.))])
    values = {key: np.concatenate(matrices, axis=1) for key, matrices in tables.items()}
    support = np.flatnonzero(values["raw_requests"].sum(axis=0) > 0)
    if len(support) < 16:
        raise ValueError(f"fewer than 16 active windows: {path}")
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(support, 16, replace=False) for _ in range(repeats)])
    distribution = {}
    for key in ("raw_requests", "4k_blocks", "chunk_accesses"):
        read, write = values[key]
        total = read + write
        supported = total > 0
        percent = 100 * write[supported] / total[supported]
        denominator = total[draws].sum(axis=1)
        draw_percent = 100 * write[draws].sum(axis=1)[denominator > 0] / denominator[denominator > 0]
        distribution[key] = {
            "window_min_max_pct": [float(percent.min()), float(percent.max())],
            "random_16_p05_p50_p95_pct": np.quantile(draw_percent, [.05, .5, .95]).tolist(),
        }
    target, _ = REFERENCE[workload]
    for key in ("count_moments", "gray_moments"):
        mean, sd = values[key]
        draw_mean, draw_sd = mean[draws], sd[draws]
        extremes = np.column_stack((draw_mean.min(axis=1), draw_mean.max(axis=1),
                                    draw_sd.min(axis=1), draw_sd.max(axis=1)))
        errors = np.abs(extremes / target - 1).mean(axis=1) * 100
        distribution[key] = {
            "paper": target,
            "random_16_extrema_p05_p50_p95": np.quantile(extremes, [.05, .5, .95], axis=0).tolist(),
            "mean_absolute_relative_error_p05_p50_p95_pct": np.quantile(errors, [.05, .5, .95]).tolist(),
        }
    return dict(workload=workload, source=str(path), origin=first_time, chunk_bytes=chunk_bytes,
                block_weighted=block_weighted,
                native_requests=total_requests, requests_in_grid=kept_requests, random_trials=repeats,
                seed=seed, windows=len(support), comparison=distribution)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=REFERENCE)
    parser.add_argument("input", type=Path)
    widths = parser.add_mutually_exclusive_group(required=True)
    widths.add_argument("--chunk-bytes", type=int, nargs="+")
    widths.add_argument("--full-span", action="store_true", help="Size the grid to cover the whole source volume")
    parser.add_argument("--repeats", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3767317)
    parser.add_argument("--block-weighted", action="store_true",
                        help="Count individual 4 KiB blocks touched in each grid cell")
    args = parser.parse_args()
    if args.full_span:
        args.chunk_bytes = [full_span_chunk_bytes(args.input)]
    if min(*args.chunk_bytes, args.repeats) < 1:
        parser.error("chunk widths and repeat count must be positive")
    if args.block_weighted and any(width % BLOCK_BYTES for width in args.chunk_bytes):
        parser.error("block-weighted chunk widths must be a multiple of 4096")
    for width in args.chunk_bytes:
        print(json.dumps(audit(args.workload, args.input, width, args.repeats, args.seed, args.block_weighted),
                         allow_nan=False), flush=True)
