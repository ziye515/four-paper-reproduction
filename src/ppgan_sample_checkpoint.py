"""Generate a reproducible 16-window set from a completed PPGAN model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ppgan import GrowG, grid, msr
from ppgan_evaluate import summary
from ppgan_table1 import compare


def sample(run, output, seed, workload):
    metadata = json.loads((run / "result.json").read_text())
    config = metadata["config"]
    _, chunks, slots = metadata["shape"]
    days = config["days"]
    train_days = days - config["holdout"]
    grids, _, _ = grid(*msr(Path(config["input"])), slots, config["slot_seconds"], chunks,
                       days, metadata["chunk_bytes"], config["cover"])
    digest = hashlib.sha256(memoryview(np.ascontiguousarray(grids, dtype="<i8"))).hexdigest()
    if digest != metadata["grid_sha256"]:
        raise ValueError("input grid differs from the grid used for the saved model")
    windows = [(day, start) for day in range(train_days, days)
               for start in range(0, grids.shape[-1] - slots + 1, config["stride"])]
    rng = np.random.default_rng(seed)
    selected = [windows[index] for index in rng.choice(len(windows), 16, replace=False)]
    real = np.stack([grids[day, :, :, start:start + slots] for day, start in selected])
    del grids

    generator = GrowG((config["base_chunks"], config["base_slots"]), config["channels"],
                      config["zdim"], config["stages"], config["head"])
    weights = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    generator.load_state_dict(weights["generator"])
    generator.eval()
    random = torch.Generator().manual_seed(seed)
    with torch.inference_mode():
        latent = torch.rand((16, config["zdim"]), generator=random) * 2 - 1
        generated = np.concatenate([
            generator(batch, config["stages"] - 1, 1.0).numpy() for batch in latent.split(1)
        ])
    counts = np.expm1(generated.astype(np.float64) * metadata["train_log_cap"])
    if not np.isfinite(counts).all() or counts.min() < 0:
        raise ValueError("invalid generated counts")

    output.mkdir(parents=True, exist_ok=True)
    rounded = np.rint(counts).astype(np.int64)
    np.savez_compressed(output / "samples.npz", heldout_counts=real,
                        generated_counts=rounded,
                        generated_normalized=generated,
                        heldout_day_and_slot=np.array(selected))
    result = {**metadata, "heldout_windows": len(selected),
              "heldout_stats": summary(real), "generated_stats": summary(rounded),
              "resampling": {"source": str(run), "seed": seed,
                             "real_windows": "random saved-stride windows on the final two trace days",
                             "device": "cpu", "precision": "float32"}}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "table1.json").write_text(json.dumps(compare(output, workload), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--seed", type=int, default=1204)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sample(args.run, args.output, args.seed, args.workload)
