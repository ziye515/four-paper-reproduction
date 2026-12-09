"""Test a training-derived short-gap decoder on saved full MQSim traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from ppgan import msr
from ppgan_mqsim import run_trace


PAGE_SLOT_COUNT_UPPER_BOUNDS = (1, 3, 7, 15, 31)


def runs_by_page(time, address, page_bytes, slot_width):
    page = address // page_bytes
    slot = time // slot_width
    order = np.lexsort((time, page, slot))
    changed = (np.diff(page[order]) != 0) | (np.diff(slot[order]) != 0)
    return order, changed


def page_slot_count_bands(group_breaks):
    counts = np.diff(np.r_[0, np.flatnonzero(group_breaks) + 1, len(group_breaks) + 1])
    bands = np.searchsorted(PAGE_SLOT_COUNT_UPPER_BOUNDS, counts)
    return np.repeat(bands, counts)


def select_capped_gaps(candidates, existing_short, needed, maximum_run):
    """Join existing runs in candidate order, capping the number of writes per run."""
    runs = np.r_[0, np.cumsum(~existing_short)]
    sizes = np.bincount(runs).tolist()
    parent = list(range(len(sizes)))

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    selected = []
    for edge in candidates:
        if len(selected) == needed:
            break
        left, right = root(runs[edge]), root(runs[edge + 1])
        size = sizes[left] + sizes[right]
        if size <= maximum_run:
            parent[right] = left
            sizes[left] = size
            selected.append(edge)
    return np.asarray(selected, dtype=np.int64)


def run(args):
    training_time, op, address, _ = msr(args.input)
    training_writes = (op == 1) & (training_time < args.training_days * 86400)
    time = np.rint(training_time[training_writes] * 1e9).astype(np.int64)
    slot_ns = args.slot_seconds * 10**9
    order, changed = runs_by_page(time, address[training_writes], args.page_bytes, slot_ns)
    gaps = np.diff(time[order])
    short_ns = args.short_us * 1000
    training_short = (~changed) & (gaps <= short_ns)
    short = gaps[training_short]
    if not len(short):
        raise ValueError("no training write reuse at the requested time resolution")
    training_short_rate = len(short) / len(time)
    if args.cap_training_chain:
        run_boundaries = np.r_[0, np.flatnonzero(~training_short) + 1, len(time)]
        max_training_run = int(np.diff(run_boundaries).max())
    if args.condition_on_page_count:
        train_bands = page_slot_count_bands(changed)
        training_by_band = []
        for band in range(len(PAGE_SLOT_COUNT_UPPER_BOUNDS) + 1):
            in_band = train_bands == band
            training_by_band.append(gaps[training_short & in_band[:-1]])
        band_writes = np.bincount(train_bands, minlength=len(training_by_band))
    rng = np.random.default_rng(args.seed)
    report = {}
    for item in args.replays:
        name, directory = item.split("=", 1)
        if name in report:
            raise ValueError(f"duplicate replay name {name}")
        source = Path(directory)
        original = json.loads((source / "result.json").read_text())
        rows = np.loadtxt(source / "requests.trace", dtype=np.int64, ndmin=2)
        clock, device, sector, length, code = rows.T
        if len(rows) != original["issued_requests"] or np.any(device) or not np.isin(code, (0, 1)).all():
            raise ValueError(f"unexpected replay inputs: {source}")
        writes = np.flatnonzero(code == 0)
        order, changed = runs_by_page(clock[writes], sector[writes] * 512, args.page_bytes, slot_ns)
        index = writes[order]
        gaps = np.diff(clock[index])
        eligible = (~changed) & (gaps > short_ns) & (gaps <= args.eligible_us * 1000)
        replacement = gaps.copy()
        if args.condition_on_page_count and len(writes):
            bands = page_slot_count_bands(changed)
            existing_short = (~changed) & (gaps <= short_ns)
            candidates = np.flatnonzero(eligible)
            eligible.fill(False)
            band_report = []
            for band, training_gaps in enumerate(training_by_band):
                in_band = bands == band
                population = int(in_band.sum())
                rate = len(training_gaps) / band_writes[band] if band_writes[band] else 0
                existing = int(np.count_nonzero(existing_short & in_band[:-1]))
                needed = max(0, round(rate * population) - existing)
                choices = candidates[in_band[:-1][candidates]]
                choices = choices[np.argsort(gaps[choices], kind="stable")]
                selected = select_capped_gaps(choices, existing_short, needed, max_training_run)
                eligible[selected] = True
                if len(selected):
                    replacement[selected] = rng.choice(training_gaps, len(selected), replace=True)
                band_report.append({"writes": population, "training_rate": rate, "existing_short_gaps": existing,
                                    "requested_compressions": needed, "compressed_gaps": len(selected)})
        elif args.match_training_rate:
            candidates = np.flatnonzero(eligible)
            existing_short = (~changed) & (gaps <= short_ns)
            existing = np.count_nonzero(existing_short)
            needed = max(0, round(training_short_rate * len(writes)) - existing)
            # Move the smallest eligible gaps first to limit timing distortion.
            candidates = candidates[np.argsort(gaps[candidates], kind="stable")]
            selected = (select_capped_gaps(candidates, existing_short, needed, max_training_run)
                        if args.cap_training_chain and len(writes) else candidates[:needed])
            eligible.fill(False)
            eligible[selected] = True
        if not args.condition_on_page_count:
            replacement[eligible] = rng.choice(short, int(eligible.sum()), replace=True)
        if args.local_chains:
            # Keep existing short gaps and compact only runs touching a selected gap.
            boundaries = np.flatnonzero(changed | (~eligible & (gaps > short_ns))) + 1
        else:
            boundaries = np.flatnonzero(changed | (gaps > args.eligible_us * 1000)) + 1
        moved_clock = clock.copy()
        for start, stop in zip(np.r_[0, boundaries], np.r_[boundaries, len(index)]):
            if eligible[start:stop - 1].any():
                moved_clock[index[start + 1:stop]] = clock[index[start]] + np.cumsum(replacement[start:stop - 1])
        if not np.array_equal(clock // slot_ns, moved_clock // slot_ns):
            raise ValueError("a timestamp crossed its replay slot")
        if not np.array_equal(clock[code == 1], moved_clock[code == 1]):
            raise ValueError("an unrelated read timestamp changed")
        trace = moved_clock / 1e9, 1 - code, sector * 512, length * 512, original["requests_before_limit"]
        result = run_trace(trace, args.mqsim, args.output / name, original["initial_occupancy_pct"],
                           original["raw_capacity_gib"], args.timeout, .999, False)
        report[name] = {"source": str(source), "modified_requests": int((moved_clock != clock).sum()),
                        "compressed_gaps": int(eligible.sum()), "native": original, "decoded": result}
        if args.condition_on_page_count:
            report[name]["page_slot_count_bands"] = band_report if len(writes) else []
        elif args.match_training_rate:
            report[name].update(existing_short_gaps=int(existing), requested_compressions=needed,
                                eligible_gaps=len(candidates), write_requests=len(writes))
        print(json.dumps({name: report[name]}), flush=True)
    settings = {"training": str(args.input), "training_days": args.training_days,
                "slot_seconds": args.slot_seconds, "page_bytes": args.page_bytes, "short_us": args.short_us,
                "eligible_us": args.eligible_us, "seed": args.seed,
                "training_short_gap_count": len(short), "training_short_gap_median_ns": float(np.median(short))}
    if args.match_training_rate:
        settings.update(match_training_rate=True, training_short_gap_rate=training_short_rate,
                        training_write_requests=len(time))
    if args.local_chains:
        settings["local_chains"] = True
    if args.cap_training_chain:
        settings["max_training_short_chain_writes"] = max_training_run
    if args.condition_on_page_count:
        settings["page_slot_count_band_upper_bounds"] = PAGE_SLOT_COUNT_UPPER_BOUNDS
        settings["page_slot_count_band_training_writes"] = band_writes.tolist()
    (args.output / "result.json").write_text(json.dumps({"settings": settings, "replays": report}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("input", "mqsim", "output"):
        parser.add_argument("--" + field, type=lambda value: Path(value).resolve(), required=True)
    for field, default in (("training-days", 5), ("slot-seconds", 150), ("page-bytes", 8192),
                           ("short-us", 100), ("eligible-us", 10000), ("timeout", 600), ("seed", 20261205)):
        parser.add_argument("--" + field, type=int, default=default)
    parser.add_argument("replays", nargs="+", metavar="NAME=DIRECTORY")
    parser.add_argument("--match-training-rate", action="store_true",
                        help="Select only enough of the smallest eligible gaps to match the training write-gap rate")
    parser.add_argument("--local-chains", action="store_true",
                        help="Stop propagating timing edits across an unselected long gap")
    parser.add_argument("--cap-training-chain", action="store_true",
                        help="Cap merged runs at the maximum short chain observed in training")
    parser.add_argument("--condition-on-page-count", action="store_true",
                        help="Fit short-gap rates and lengths by the number of writes to a page in a slot")
    args = parser.parse_args()
    if min(args.training_days, args.slot_seconds, args.page_bytes, args.short_us, args.timeout) <= 0 or args.eligible_us <= args.short_us:
        parser.error("the upper eligible gap must exceed the positive short-gap threshold")
    if args.cap_training_chain and not (args.local_chains and args.match_training_rate):
        parser.error("--cap-training-chain requires --local-chains and --match-training-rate")
    if args.condition_on_page_count and not args.cap_training_chain:
        parser.error("--condition-on-page-count requires --cap-training-chain")
    run(args)
