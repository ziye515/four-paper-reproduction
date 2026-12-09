"""Spread a fixed LLGAN input budget across development periods."""
import argparse
import bz2
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def sample(source, output, period_records, sample_records, periods, window, seed):
    rng = np.random.default_rng(seed)
    segments = []
    digest = hashlib.sha256()
    output.parent.mkdir(parents=True, exist_ok=True)
    open_source = bz2.open if source.suffix == ".bz2" else gzip.open
    with open_source(source, "rb") as original, output.open("xb") as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as sampled:
            for period in range(periods):
                # Select whole windows without conditioning on request contents.
                candidates = period_records // window
                selection = set(rng.choice(candidates, sample_records // window, replace=False).tolist())
                start = period * period_records
                for index in range(period_records):
                    line = original.readline()
                    if not line or not line.strip():
                        raise ValueError("expected uninterrupted, headerless records through development boundary")
                    if index // window in selection:
                        sampled.write(line)
                        digest.update(line)
                segments.append({"first_record": start + 1, "last_record": start + period_records,
                                 "selected_window_start_records": [start + i * window + 1 for i in sorted(selection)]})
    result = {"input": str(source), "output": str(output), "seed": seed, "window": window,
              "records": sample_records * periods, "development_end_record": period_records * periods,
              "sample_sha256_uncompressed": digest.hexdigest(), "periods": segments}
    with output.with_suffix(".sampling.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "periods"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--period-records", type=int, default=60_000)
    parser.add_argument("--sample-records", type=int, default=6_000)
    parser.add_argument("--periods", type=int, default=10)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if (min(args.period_records, args.sample_records, args.periods, args.window) < 1
            or args.sample_records > args.period_records or args.sample_records % args.window
            or args.period_records % args.window):
        parser.error("periods and samples must consist of whole windows")
    sample(args.input, args.output, args.period_records, args.sample_records, args.periods, args.window, args.seed)
