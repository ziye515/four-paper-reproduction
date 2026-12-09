"""Align generated address ranks to training ranks without changing count values."""
import argparse
import json
from pathlib import Path

import numpy as np

from ppgan import msr


def align(args):
    metadata = json.loads((args.run / "result.json").read_text())
    config = metadata["config"]
    _, chunks, _ = metadata["shape"]
    time, operation, offsets, _ = msr(args.input)
    train = time < (config["days"] - config["holdout"]) * 86400
    addresses = offsets[train] // metadata["chunk_bytes"]
    labels = operation[train].astype(np.int64) * chunks + addresses
    ranks = np.bincount(labels, minlength=2 * chunks).reshape(2, chunks)
    destination = np.argsort(-ranks, axis=1, kind="stable")
    with np.load(args.run / "samples.npz", allow_pickle=False) as bundle:
        arrays = {key: bundle[key] for key in bundle.files}
    counts = arrays["generated_counts"]
    source = np.argsort(-counts.sum(axis=(0, 3)), axis=1, kind="stable")
    for channel in range(2):
        for key in ("generated_counts", "generated_normalized"):
            values = arrays[key]
            values[:, channel, destination[channel], :] = values[:, channel, source[channel], :].copy()
    outside = (counts.sum(axis=(0, 3)) * (ranks == 0)).sum(axis=1)
    metadata["address_rank_alignment"] = {"input_model": str(args.run), "training_input": str(args.input),
                                          "outside_training_starts": outside.tolist(),
                                          "generated_requests_by_channel": counts.sum(axis=(0, 2, 3)).tolist()}
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "samples.npz", **arrays)
    (args.output / "result.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata["address_rank_alignment"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "run", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    align(parser.parse_args())
