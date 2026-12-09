"""Screen uniform decoding of observed PPGAN write grids over every within-day window."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ppgan_trace_input import msr


def rolling_upper(slots, pages, day_slots, width):
    """Each access counts once per window; the first access to a page contributes a miss."""
    starts = day_slots - width + 1
    order = torch.argsort(pages * day_slots + slots)
    slots, pages = slots[order], pages[order]
    previous = torch.full_like(slots, -1)
    previous[1:] = torch.where(pages[1:] == pages[:-1], slots[:-1], -1)
    stop = slots.clamp(max=starts - 1) + 1
    begin = (slots - width + 1).clamp(min=0)

    def window_counts(first):
        active = first < stop
        positive = torch.bincount(first[active], minlength=starts + 1)
        negative = torch.bincount(stop[active], minlength=starts + 1)
        return (positive - negative).cumsum(0)[:-1]

    queries = window_counts(begin)
    misses = window_counts(torch.maximum(begin, previous + 1))
    return (1 - misses.double() / queries).cpu().numpy()


def run(args):
    cfg = json.loads((args.run / "result.json").read_text())
    width, chunks = cfg["shape"][-1], cfg["shape"][-2]
    window_seconds = cfg["config"]["slot_seconds"]
    days = cfg["config"]["days"]
    day_slots = 86400 // window_seconds
    chunk_bytes = cfg["chunk_bytes"]
    if 86400 % window_seconds or not cfg["config"]["cover"] or chunk_bytes % 512:
        raise ValueError("expected whole time slots and sector-aligned, overlap-counted address blocks")
    time, op, address, length = msr(Path(cfg["config"]["input"]))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(512 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    output = dict(input=cfg["config"]["input"], chunk_bytes=chunk_bytes, page_bytes=8192,
                  request_bytes=args.request_bytes, grid_window_slots=width, seconds_per_slot=window_seconds,
                  device=str(device), runs=[], target=0.84, state="running")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.output)

    if args.output.exists():
        raise FileExistsError(args.output)
    publish()
    # Trace time is relative to the first request, as in training.
    for day in range(days):
        selected = (op == 1) & (time >= day * 86400) & (time < (day + 1) * 86400)
        first_chunk = address[selected] // chunk_bytes
        last_chunk = (address[selected] + length[selected] - 1) // chunk_bytes
        if np.any(last_chunk >= chunks):
            raise ValueError("raw request lies outside saved grid")
        counts = last_chunk - first_chunk + 1
        cells = np.repeat(first_chunk - (np.cumsum(counts) - counts), counts) + np.arange(counts.sum())
        slot = np.repeat(((time[selected] - day * 86400) / window_seconds).astype(np.int64), counts)
        for align in (512, 4096):
            # Endpoints stay inside the original 8 MB block, even when it is not 4 KiB aligned.
            base = (cells * chunk_bytes + align - 1) // align
            possibilities = ((cells + 1) * chunk_bytes - args.request_bytes) // align - base + 1
            for seed in args.seeds:
                rng = np.random.default_rng([seed, day, align])
                start = (base + rng.integers(possibilities)) * align
                page, last = start // 8192, (start + args.request_bytes - 1) // 8192
                spans = last - page + 1
                page_offsets = np.arange(spans.sum()) - np.repeat(np.cumsum(spans) - spans, spans)
                slots = torch.as_tensor(np.repeat(slot, spans), device=device)
                pages = torch.as_tensor(np.repeat(page, spans) + page_offsets, device=device)
                upper = rolling_upper(slots, pages, day_slots, width)
                valid = np.isfinite(upper)
                if valid.any():
                    best = int(np.nanargmax(upper))
                    output["runs"].append(dict(day=day + 1, align=align, seed=seed, windows=int(valid.sum()),
                        peak_start_slot=best, max_upper=float(upper[best]), median_upper=float(np.nanmedian(upper)),
                        reaching_target=int(np.count_nonzero(upper >= output["target"]))))
        publish()
    if device.type == "cuda":
        output["peak_reserved_mib"] = torch.cuda.max_memory_reserved() // 2**20
    output["state"] = "complete"
    publish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[1729, 2718, 31415, 1204])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--request-bytes", type=int, choices=(4096, 8192, 16384), default=4096)
    run(p.parse_args())
