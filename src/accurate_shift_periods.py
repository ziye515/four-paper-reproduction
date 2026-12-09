"""Move complete generated LLGAN periods to training-observed address regions."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from accurate import read_trace, split_trace


def run(args):
    metadata = json.loads((args.run / "result.json").read_text())
    cfg = SimpleNamespace(**metadata["config"])
    if cfg.schema != "systor" or cfg.split != "windows":
        raise ValueError("period layout requires Systor byte offsets and the window split")
    real, fields, _ = read_trace(args.input, cfg.schema, cfg.records)
    if hashlib.sha256(real.astype("<f8").tobytes()).hexdigest() != metadata["input_prefix_f64le_sha256"]:
        raise ValueError("input differs from the generator's fitted source")
    training, _ = split_trace(real, cfg)
    offset, size = fields.index("offset"), fields.index("size")
    if len(training) % args.training_period_records:
        raise ValueError("training periods must partition the fitted rows")
    anchors = np.median(training[:, offset].reshape(-1, args.training_period_records), axis=1)
    lower = training[:, offset].min()
    upper = (training[:, offset] + training[:, size]).max()
    with np.load(args.run / "trace.npz", allow_pickle=False) as bundle:
        arrays = {name: bundle[name] for name in bundle.files}
    if tuple(arrays["fields"]) != fields or len(np.unique(training[:, fields.index("lun")])) != 1:
        raise ValueError("expected one LUN and matching trace fields")
    generated = arrays["generated"]
    rng = np.random.default_rng(args.seed)
    shifts = []
    for first in range(0, len(generated), args.generated_period_records):
        block = generated[first:first + args.generated_period_records]
        median = np.median(block[:, offset])
        page = args.page_bytes
        min_shift = int(np.ceil((lower - block[:, offset].min()) / page))
        max_shift = int(np.floor((upper - (block[:, offset] + block[:, size]).max()) / page))
        delta = 0
        anchor = float(rng.choice(anchors))
        if min_shift <= max_shift:
            delta = int(np.clip(np.rint((anchor - median) / page), min_shift, max_shift)) * page
            block[:, offset] += delta
        shifts.append({"first_record": first + 1, "records": len(block), "training_anchor": anchor,
                       "requested_shift_bytes": round((anchor - median) / page) * page,
                       "shift_bytes": delta, "has_feasible_shift": min_shift <= max_shift})
    metadata["period_translation"] = {
        "input": str(args.input), "generator": str(args.run), "seed": args.seed,
        "page_bytes": args.page_bytes, "training_period_records": args.training_period_records,
        "generated_period_records": args.generated_period_records,
        "training_address_bounds_bytes": [float(lower), float(upper)], "shifts": shifts,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "trace.npz", **arrays)
    (args.output / "result.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metadata["period_translation"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--training-period-records", type=int, default=4800)
    parser.add_argument("--generated-period-records", type=int, default=60000)
    parser.add_argument("--page-bytes", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    if min(args.training_period_records, args.generated_period_records, args.page_bytes) < 1:
        parser.error("period and page sizes must be positive")
    run(args)
