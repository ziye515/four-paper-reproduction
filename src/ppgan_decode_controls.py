"""Measure MQSim's response to decoding changes on one fixed PPGAN holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from ppgan import msr
from ppgan_mqsim import real_window, run_trace, trace_from_grid, training_burst_templates


def window_counts(operation, chunk, slot, shape, last_chunk=None):
    if last_chunk is None:
        counts = np.zeros(shape, dtype=np.int64)
        np.add.at(counts, (operation, chunk, slot), 1)
        return counts
    difference = np.zeros((shape[0], shape[1] + 1, shape[2]), dtype=np.int64)
    np.add.at(difference, (operation, chunk, slot), 1)
    np.add.at(difference, (operation, last_chunk + 1, slot), -1)
    return np.cumsum(difference[:, :-1], axis=1)


def run(args):
    setup = json.loads((args.run / "result.json").read_text())
    shape = tuple(setup["shape"])
    slot_seconds = setup["config"]["slot_seconds"]
    chunk_bytes = setup["chunk_bytes"]
    with np.load(args.run / "samples.npz", allow_pickle=False) as samples:
        day, start_slot = map(int, samples["heldout_day_and_slot"][args.window])
        expected_counts = samples["heldout_counts"][args.window]
        generated = samples["generated_counts"][args.window]

    source = msr(args.input)
    raw = real_window(source, day, start_slot, shape[-1], slot_seconds,
                      np.random.default_rng(args.seed), 0)
    time, op, address, size, rows = raw
    chunk = address // chunk_bytes
    slot = (time / slot_seconds).astype(np.int64)
    last = (address + size - 1) // chunk_bytes if setup["config"]["cover"] else chunk
    full_counts = window_counts(op, chunk, slot, shape, last)
    if not np.array_equal(expected_counts, full_counts):
        raise ValueError("reconstructed real window differs from the saved holdout grid")

    rng = np.random.default_rng(args.seed + args.window)
    if args.max_events and rows > args.max_events:
        chosen = rng.choice(rows, args.max_events, replace=False)
        time, op, address, size, chunk, slot = (
            column[chosen] for column in (time, op, address, size, chunk, slot))
    selected_counts = window_counts(op, chunk, slot, shape)
    random_time = slot * slot_seconds + rng.random(len(slot)) * slot_seconds
    offset_sector = (rng.random(len(slot)) * (chunk_bytes // 512)).astype(np.int64)
    random_address = chunk * chunk_bytes + offset_sector * 512
    fixed_size = np.full_like(size, 4096)
    cases = {
        "real": (time, op, address, size, rows),
        "random-time": (random_time, op, address, size, rows),
        "random-address": (time, op, random_address, size, rows),
        "fixed-size": (time, op, address, fixed_size, rows),
        "real-start-grid": trace_from_grid(selected_counts, chunk_bytes, slot_seconds, rng, 0),
        "real-overlap-grid": trace_from_grid(full_counts, chunk_bytes, slot_seconds, rng, args.max_events),
        "generated-grid": trace_from_grid(generated, chunk_bytes, slot_seconds, rng, args.max_events),
    }
    if any(name.endswith("-joint-slots") for name in args.controls):
        config = setup["config"]
        bursts = training_burst_templates(source, chunk_bytes, config["days"] - config["holdout"],
                                          slot_seconds, shape[1])
        for name, counts in (("real-joint-slots", full_counts), ("generated-joint-slots", generated)):
            if name in args.controls:
                cases[name] = trace_from_grid(counts, chunk_bytes, slot_seconds,
                                              np.random.default_rng(args.seed + args.window),
                                              args.max_events, bursts=bursts)
    settings = (args.initial_occupancy, args.capacity_gib, args.timeout, .999)
    args.output.mkdir(parents=True, exist_ok=True)

    def replay(name, trace):
        if name == "real" and args.reuse_real is not None:
            directory = args.reuse_real
            reuse = True
        else:
            directory = args.output / name
            reuse = (directory / "result.json").is_file()
        result = run_trace(trace, args.mqsim, directory, *settings, reuse)
        print(json.dumps({name: result}), flush=True)
        return {"evidence": str(directory), **result}

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        tasks = {name: executor.submit(replay, name, cases[name]) for name in args.controls}
        results = {name: task.result() for name, task in tasks.items()}
    result = {
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "day_zero_based": day, "start_slot": start_slot, "slot_seconds": slot_seconds,
        "chunk_bytes": chunk_bytes, "raw_requests": rows,
        "all_touched_chunk_counts": int(full_counts.sum()),
        "selected_start_chunk_counts": int(selected_counts.sum()),
        "matches_saved_holdout_grid": True,
        "write_hit_denominator": "Write page transactions checked once for LPA presence in the write cache.",
        "results": results,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "input", "mqsim", "output"):
        parser.add_argument("--" + key, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--reuse-real", type=lambda value: Path(value).resolve())
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--max-events", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--capacity-gib", type=int, choices=(32, 64, 128, 256, 512), default=512)
    parser.add_argument("--initial-occupancy", type=int, default=100)
    parser.add_argument("--controls", nargs="+",
                        choices=("real", "random-time", "random-address", "fixed-size", "real-start-grid",
                                 "real-overlap-grid", "generated-grid", "real-joint-slots",
                                 "generated-joint-slots"),
                        default=("real", "random-time", "random-address", "fixed-size", "real-start-grid",
                                 "real-overlap-grid", "generated-grid"))
    parser.add_argument("--timeout", type=int, default=360)
    args = parser.parse_args()
    if (min(args.window, args.max_events) < 0 or min(args.workers, args.timeout) < 1
            or len(set(args.controls)) != len(args.controls) or not 0 <= args.initial_occupancy <= 100):
        parser.error("invalid window, event cap, worker count or timeout")
    run(args)
