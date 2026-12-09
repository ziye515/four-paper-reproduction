"""Measure write-page reuse and compare with the MQSim hit count."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ppgan_mqsim import run_trace


REUSE_GAPS_US = (10, 100, 1000, 10_000, 100_000, 1_000_000)


def replay_with_removal_counters(source, output, simulator, timeout):
    """Use the same sector spans and configuration as the saved replay."""
    ns, _, first, count, code = np.loadtxt(source / "requests.trace", dtype=np.int64, ndmin=2).T
    original = json.loads((source / "result.json").read_text())
    trace = (ns / 1e9, 1 - code, first * 512, count * 512, original["requests_before_limit"])
    result = run_trace(trace, simulator, output, original["initial_occupancy_pct"],
                       original["raw_capacity_gib"], timeout, .999, False)
    for name in ("requests.trace", "ssd.xml", "workload.xml"):
        if (source / name).read_bytes() != (output / name).read_bytes():
            raise ValueError(f"instrumented replay changed {name} for {source}")
    for name in ("requests", "write_hits", "tested_write_pages",
                 "device_response_time_us_p50_p90_p99"):
        if original[name] != result[name]:
            raise ValueError(f"instrumented replay changed {name} for {source}")
    if "write_cache_flash_completion_removals" not in result:
        raise ValueError(f"missing removal counters for {source}")
    return analyze(output)


def analyze(directory):
    settings = ET.parse(directory / "ssd.xml")
    page_bytes = int(settings.findtext(".//Page_Capacity"))
    capacity_bytes = int(settings.findtext(".//Data_Cache_Capacity"))
    sectors_per_page = page_bytes // 512
    cache_pages = capacity_bytes // page_bytes
    trace = np.loadtxt(directory / "requests.trace", dtype=np.int64, ndmin=2)
    clock, _, start, length, operation = trace.T
    if (np.diff(clock) < 0).any() or (length < 1).any() or (start < 0).any():
        raise ValueError(f"invalid MQSim trace in {directory}")
    if not np.isin(operation, (0, 1)).all():
        raise ValueError(f"invalid MQSim operation in {directory}")
    cache = OrderedDict()
    touched, repeat, cache_hits = set(), 0, 0
    last_seen = {}
    gaps = []
    pages = 0
    writes = operation == 0
    for arrival, sector, count in zip(clock[writes], start[writes], length[writes]):
        beginning = int(sector) // sectors_per_page
        finish = (int(sector) + int(count) - 1) // sectors_per_page
        arrival = int(arrival)
        for page in range(beginning, finish + 1):
            pages += 1
            repeat += page in touched
            touched.add(page)
            if page in last_seen:
                gaps.append(arrival - last_seen[page])
            last_seen[page] = arrival
            if page in cache:
                cache.move_to_end(page)
                cache_hits += 1
            else:
                cache[page] = None
                if len(cache) > cache_pages:
                    cache.popitem(last=False)

    replay = json.loads((directory / "result.json").read_text())
    if not replay["accepted"] or len(trace) != replay["issued_requests"]:
        raise ValueError(f"raw trace differs from accepted simulator input in {directory}")
    repeat_gaps = np.asarray(gaps, dtype=np.int64)
    return {
        "replay": str(directory), "requests": len(trace), "page_bytes": page_bytes,
        "capacity_bytes": capacity_bytes, "write_pages": pages, "unique_write_pages": len(touched),
        "repeat_page_ratio": repeat / pages if pages else None,
        "arrival_order_write_lru_hit_ratio": cache_hits / pages if pages else None,
        "mqsim_write_page_hit_ratio": replay["write_hit_ratio"],
        "mqsim_write_page_transactions": replay["tested_write_pages"],
        "write_page_reuse_within_us_fraction": {
            str(limit): float(np.count_nonzero(repeat_gaps <= limit * 1000) / pages) if pages else None
            for limit in REUSE_GAPS_US
        },
        **{key: value for key, value in replay.items() if key in
           ("write_cache_capacity_evictions", "write_cache_flash_completion_removals")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--instrumented-mqsim", type=Path)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    if args.instrumented_mqsim:
        cases = [replay_with_removal_counters(
            path, args.output.parent / f"replay-{index + 1:02}", args.instrumented_mqsim.resolve(), args.timeout)
            for index, path in enumerate(args.cases)]
    else:
        cases = [analyze(path) for path in args.cases]
    result = {
        "scope": "Sector spans in replay arrival order. LRU uses a cold write-only page cache. "
                 "MQSim may reorder accesses and apply a device address mapping.",
        "original_replays": [str(path) for path in args.cases],
        "cases": cases,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
