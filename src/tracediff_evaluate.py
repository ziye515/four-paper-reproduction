"""Recompute the TraceDiff paper's two groups of metrics from rollout CSVs."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from tracediff_metrics import acf, measures


TIME_FACTORS = {"ticks": 1., "microseconds": 0.1, "milliseconds": 0.0001, "seconds": 1e-7}
ADDRESS_FACTORS = {"bytes": 1., "sectors512": 1 / 512}


def valid_end_addresses(trace, path):
    mismatch = set(np.flatnonzero(trace[:, 2] + trace[:, 3] != trace[:, 4]))
    if not mismatch:
        return True
    # The adjusted decoder writes exact integers, which can round differently
    # when three large columns are independently converted to binary64.
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        for index, row in enumerate(reader):
            if index in mismatch:
                start, size, end = (Decimal(value).as_integer_ratio() for value in row[2:5])
                if all(value[1] == 1 for value in (start, size, end)) and start[0] + size[0] == end[0]:
                    mismatch.remove(index)
    return not mismatch


def evaluate(data_root, generation, lags, time_unit="ticks", address_unit="bytes", output=None,
             index_name="test_idx.txt"):
    summary = json.loads((generation / "summary.json").read_text(encoding="utf8"))
    index_name = index_name or summary.get("config", {}).get("test_idx", "test_idx.txt")
    index = (data_root / index_name).read_text().splitlines()
    results = []
    uses_observed_history = summary.get("config", {}).get("observed_history", False)
    for case in summary["cases"]:
        folder = generation / Path(case["metrics_file"]).parent.name
        raw = np.loadtxt(data_root / index[case["test_index"]].split()[0], delimiter=",")
        real_path, = folder.glob("real_tail_*.csv")
        fake_path, = folder.glob("generated_*.csv")
        real, fake = (np.loadtxt(p, delimiter=",", skiprows=1) for p in (real_path, fake_path))
        context = int(summary.get("config", {}).get("context_len", len(raw) - len(real)))
        if not np.array_equal(real, raw[context:context + len(real)]) or len(real) != len(fake):
            raise ValueError(f"unexpected held-out alignment: {folder}")
        warm_timestamp = raw[context - 1, 0]
        values = []
        for trace, path in ((real, real_path), (fake, fake_path)):
            iat = np.diff(trace[:, 0], prepend=warm_timestamp)
            if (not np.isfinite(trace).all() or (iat < 0).any()
                    or not valid_end_addresses(trace, path)):
                raise ValueError(f"invalid field relation in: {folder}")
            values.append(np.column_stack((iat, trace[:, 2], trace[:, 1], trace[:, 3])))
        scales = np.array([TIME_FACTORS[time_unit], ADDRESS_FACTORS[address_unit], 1., 1.])
        metric = measures(*(v * scales for v in values), lags)
        metric["acf_error_log_iat"] = metric["acf_error"]
        a, b = (v[:, 0] for v in values)
        metric["acf_error"] = float(np.abs(acf(a, lags) - acf(b, lags)).mean())
        if uses_observed_history:
            previous = raw[context - 1:context + len(real) - 1]
            metric["previous_event_op_accuracy"] = float((real[:, 1] == previous[:, 1]).mean())
            metric["previous_event_size_accuracy"] = float((real[:, 3] == previous[:, 3]).mean())
        results.append({"test_index": case["test_index"], "window": index[case["test_index"]].split()[0],
                        "context": context, "events": len(real),
                        "max_iat_real_and_generated_ticks": [float(v[:, 0].max()) for v in values],
                        "metrics": metric})
    aggregate = {}
    for name in results[0]["metrics"]:
        values = np.asarray([item["metrics"][name] for item in results])
        aggregate[name] = {"mean": float(values.mean()), "sd": float(values.std())}
    default_scope = ("author-code one-step prediction with observed histories on held-out MSR segments"
                     if uses_observed_history
                     else "author-code free rollouts on held-out MSR segments")
    out = {"scope": summary.get("method", default_scope),
           "time_unit": "100 ns FILETIME ticks" if time_unit == "ticks" else time_unit,
           "address_unit": address_unit, "size_unit": "bytes",
           "log": "natural log1p", "jsd_log_base": 2, "acf_lags": lags,
           "aggregate": aggregate, "cases": results}
    if address_unit == "bytes":
        out["address_and_size_unit"] = "byte"
    if index_name != "test_idx.txt":
        out["index_file"] = index_name
    destination = output or generation / "paper-metrics.json"
    destination.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps(aggregate))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("generation", type=Path)
    parser.add_argument("--lags", type=int, default=40)
    parser.add_argument("--iat-unit", choices=TIME_FACTORS, default="ticks")
    parser.add_argument("--address-unit", choices=ADDRESS_FACTORS, default="bytes")
    parser.add_argument("--index", help="Override the split recorded in the generation summary")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None and (args.iat_unit != "ticks" or args.address_unit != "bytes"):
        parser.error("supply --output to retain the default scoring evidence")
    evaluate(args.data_root, args.generation, args.lags, args.iat_unit, args.address_unit, args.output, args.index)
