"""Generate and conditionally decode an LLGAN confirmation trace from released weights."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from llgan_150 import decode, partitions
from accurate import Discriminator, Generator, TraceCodec, generate, read_trace, split_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Directory containing model.pt and result.json")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay-original", action="store_true",
                        help="Restore the confirmation run's pre-generation CPU RNG position")
    args = parser.parse_args()

    metadata = json.loads((args.weights / "result.json").read_text())
    cfg = SimpleNamespace(**metadata["config"])
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    raw, fields, ids = read_trace(args.input, cfg.schema, cfg.records)
    fingerprint = hashlib.sha256(raw.astype("<f8").tobytes()).hexdigest()
    if fingerprint != metadata["input_prefix_f64le_sha256"] or list(fields) != metadata["fields"]:
        raise ValueError("input prefix differs from the training trace")

    train, valid = split_trace(raw, cfg)
    offset, size, op = (fields.index(name) for name in ("offset", "size", "opcode"))
    if cfg.trim_training_windows:
        q = cfg.trim_training_windows
        lower, upper = np.quantile(train[:, [offset, size]], [q, 1 - q], axis=0)
        windows = train.reshape(-1, cfg.steps, len(fields))
        values = windows[:, :, [offset, size]]
        keep = ((values >= lower) & (values <= upper)).all(axis=(1, 2))
        train = windows[keep].reshape(-1, len(fields))
    if len(train) != metadata["train_rows"]:
        raise ValueError("unexpected number of training rows")
    model = Generator(cfg.steps, len(fields), cfg.width, cfg.g_layers, False, op, cfg.stochastic_opcode)
    model.load_state_dict(torch.load(args.weights / "model.pt", weights_only=True)["generator"])
    model.eval()
    if args.replay_original:
        # Match the CPU draws made by the confirmation training loop.
        if cfg.device != "cpu" or cfg.stochastic_opcode or cfg.kernel_weight:
            raise ValueError("unsupported confirmation RNG schedule")
        Discriminator(cfg.method, cfg.steps, len(fields), cfg.width, cfg.d_layers,
                      cfg.discriminator_feedback, cfg.zero_discriminator_feedback)
        validation = min(cfg.eval_rows, len(valid))
        window_capacity = cfg.batch * cfg.steps
        for _ in range(cfg.epochs):
            for _ in range(cfg.updates * (1 + cfg.g_rounds)):
                torch.randn((cfg.batch, cfg.steps, 10))
            for start in range(0, validation, window_capacity):
                count = min(window_capacity, validation - start)
                sequences = (count + cfg.steps - 1) // cfg.steps
                torch.randn((sequences, cfg.steps, 10))
    else:
        torch.manual_seed(cfg.seed)
    draws = generate(model, cfg, torch.device("cpu"), cfg.generate)
    rows = TraceCodec(train, op, cfg.scale).decode(draws)
    block = 1024 if cfg.schema == "k5" else 512
    rows[:, size] = np.maximum(block, np.round(rows[:, size] / block) * block)
    rows[:, offset] = np.maximum(0, np.rint(rows[:, offset]))
    rows[:, op] = np.rint(rows[:, op])
    ident = next(fields.index(name) for name in ("volume", "unit", "lun") if name in fields)
    rows[:, ident] = np.clip(np.rint(rows[:, ident]), 0, len(ids) - 1)
    output = decode(rows, raw[partitions()[0]], fields)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "trace.npz", generated=output, fields=fields, id_values=ids)
    metadata["config"]["input"] = str(args.input)
    metadata["decoder"] = "conditional"
    metadata["original_rng"] = args.replay_original
    (args.output / "result.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
