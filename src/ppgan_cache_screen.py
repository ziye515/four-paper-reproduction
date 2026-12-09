"""Screen frozen PPGAN traces against the cold write-cache bound on development windows."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ppgan_mqsim import real_window, trace_from_grid, training_burst_templates
from ppgan_trace_input import msr


def page_statistics(trace):
    time, op, address, size, _ = trace
    writes = np.flatnonzero(op == 1)
    if not len(writes):
        return dict(queries=0, pages=0, upper=None, short=None)
    first = address[writes] // 8192
    last = (address[writes] + size[writes] - 1) // 8192
    lengths = last - first + 1
    total = int(lengths.sum())
    starts = np.cumsum(lengths) - lengths
    pages = np.repeat(first - starts, lengths) + np.arange(total)
    times = np.repeat(time[writes], lengths)
    order = np.lexsort((times, pages))
    repeated = np.diff(pages[order]) == 0
    unique = total - int(repeated.sum())
    short = np.count_nonzero(repeated & (np.diff(times[order]) <= 0.0001))
    return dict(queries=total, pages=unique, upper=(total - unique) / total, short=short / total)


def main(root, case, output):
    setup = json.loads((root / "training" / case / "result.json").read_text())
    local = msr(Path(setup["config"]["input"]))
    width, seconds = setup["chunk_bytes"], setup["config"]["slot_seconds"]
    days = setup["config"]["days"] - setup["config"]["holdout"]
    sys.path.insert(0, str(root / "source"))
    from run_ppgan_parallel import publish
    report = dict(case=case, target=0.84, windows=[], state="running")
    output.parent.mkdir(parents=True, exist_ok=True)
    publish(output, report)
    bursts = None
    for name, base, joint in [
        ("direct-uniform", root / "training" / case, False),
        ("calibrated-uniform", root / "scores" / case / "calibrated", False),
        ("calibrated-joint", root / "scores" / case / "calibrated", True),
    ]:
        with np.load(base / "samples.npz") as sample:
            grids = sample["generated_counts"][:2]
            locations = sample["heldout_day_and_slot"][:2]
        if joint:
            bursts = training_burst_templates(local, width, days, seconds, grids.shape[2])
        for index, (counts, (day, slot)) in enumerate(zip(grids, locations)):
            rng = np.random.default_rng(20261204 + index)
            real = real_window(local, day, slot, counts.shape[-1], seconds, rng, 0)
            fake = trace_from_grid(counts, width, seconds, rng, 0, bursts=bursts)
            report["windows"].append(dict(profile=name, window=index + 1, real=page_statistics(real),
                                          generated=page_statistics(fake)))
            publish(output, report)
        rows = report["windows"][-2:]
        for row in rows:
            upper = row["generated"]["upper"]
            row["below_target_bound"] = upper is None or upper < report["target"]
        publish(output, report)
    report["state"] = "complete"
    publish(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.root.resolve(), args.case, args.output)
