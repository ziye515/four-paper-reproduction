"""Run the one-hour prxy_0 size-decoder experiment with adaptive concurrency."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path("/home/ziye/four-trace-reproduction/reproduction-v2")
SOURCE = ROOT / "tracediff-size-hour/source/external/TraceDiff"
DATA = ROOT / "tracediff-author-r2/prxy_0/data"
CHECKPOINT = ROOT / "tracediff-progressive/prxy_0/epoch-100/train/final_model.pth"
OUTPUT = ROOT / "tracediff-size-hour"
CASES = (1, 3, 4)
SEED = 3407
GEN_LENGTH = 1000
SAMPLE_STEPS = 50
TRAIN_WINDOWS = 8192
GROUPS = ("B0", "B1", "M1", "M2")
GPU_MIN_FREE = 1536
RAM_MIN_FREE = 2048

sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(OUTPUT / "source/src"))

from Trace.DiffusionModels.diffusionModels.simpleDiffusion.simpleDiffusion import DiffusionModel
from Trace.DiffusionModels.generate_structured_diffusion import (
    _decode_ids, _denormalize_delta_t, _denormalize_start_lba,
    _model_args_from_checkpoint, _sample_state,
)
from Trace.DiffusionModels.structured_target_builder import (
    ContextFeatureNormalizer, EventTargetBuilder, StructuredRolloutDataset,
    StructuredWindowDataset,
)
from Trace.DiffusionModels.structured_diffusion_model import StructuredDiffusionModel
from tracediff_evaluate import evaluate


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_state():
    values = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=8,
    ).strip().split(",")
    ram = next(int(row.split()[1]) // 1024 for row in Path("/proc/meminfo").read_text().splitlines()
               if row.startswith("MemAvailable:"))
    return {
        "utilization": int(values[0]), "memory_used": int(values[1]),
        "memory_free": int(values[2]), "memory_total": int(values[3]),
        "temperature": int(values[4]), "ram_available": ram,
    }


def load_model():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    args = type("Args", (), checkpoint["args"])()
    args = _model_args_from_checkpoint(args, checkpoint)
    builder = EventTargetBuilder.from_metadata(checkpoint["builder_metadata"])
    model = StructuredDiffusionModel(
        num_size_classes=builder.num_size_classes,
        d_state=int(args.d_state), d_cond=int(args.d_cond), d_event=128,
        d_hidden=256, history_layers=int(args.history_layers),
        history_use_grad_checkpoint=bool(int(args.history_grad_checkpoint)),
        history_norm_first=bool(int(args.history_norm_first)),
        dt_bins=int(args.dt_bins), start_coarse_bins=int(args.start_coarse_bins),
        start_fine_bins=int(args.start_fine_bins), attr_embed_dim=int(args.attr_embed_dim),
        dit_depth=int(getattr(args, "dit_depth", 6)),
    )
    ddpm = DiffusionModel(
        schedule_name="linear_beta_schedule", timesteps=int(args.timesteps),
        beta_start=float(args.beta_start), beta_end=float(args.beta_end),
        denoise_model=model,
    )
    ddpm.load_state_dict(checkpoint["model_state_dict"], strict=True)
    ddpm.cuda().eval()
    return checkpoint, args, builder, model, ddpm


class SizeHead(nn.Module):
    def __init__(self, classes, mode):
        super().__init__()
        self.mode = mode
        extra = classes if mode == "m2" else 0
        self.net = nn.Sequential(
            nn.Linear(256 + extra, 256), nn.SiLU(),
            nn.Linear(256, classes if mode == "m1" else classes + 1),
        )

    def forward(self, features, previous=None):
        if self.mode == "m2":
            one_hot = F.one_hot(previous, self.net[0].in_features - 256).float()
            output = self.net(torch.cat([features, one_hot], dim=-1))
            return output[:, 0], output[:, 1:]
        return self.net(features)


def extract_features():
    _, args, builder, model, _ = load_model()
    normalizer = ContextFeatureNormalizer(str(DATA), normalize_mode=str(args.normalize_mode))
    dataset = StructuredWindowDataset(
        data_root=str(DATA), index_filename="train_idx.txt",
        context_len=int(args.context_len), segment_size=int(args.segment_size),
        normalizer=normalizer, target_builder=builder, preload=True,
    )
    rng = np.random.default_rng(SEED)
    indices = np.sort(rng.choice(len(dataset), TRAIN_WINDOWS, replace=False))
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=8,
                        shuffle=False, num_workers=0, pin_memory=True)
    features, labels, previous = [], [], []
    with torch.no_grad():
        for batch in loader:
            context = batch["context_events"].cuda(non_blocking=True)
            _, condition, _ = model.encode_condition_sequence(context)
            features.append(condition.float().cpu())
            labels.append(batch["size_label"].long())
            previous.append(batch["context_events"][:, -1, 3].float())
    features = torch.cat(features)
    labels = torch.cat(labels)
    previous_values = torch.cat(previous).numpy()
    previous_ids = torch.tensor(
        [int(builder.size_vocab.transform(np.asarray([value]))[0]) for value in previous_values],
        dtype=torch.long,
    )
    torch.save({"features": features, "labels": labels, "previous_ids": previous_ids,
                "indices": indices.tolist(), "checkpoint_sha256": sha256(CHECKPOINT)},
               OUTPUT / "features.pt")
    return builder, features, labels, previous_ids


def train_heads():
    builder, features, labels, previous_ids = extract_features()
    for name, mode in (("M1", "m1"), ("M2", "m2")):
        head = SizeHead(builder.num_size_classes, mode).cuda()
        optimizer = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(SEED)
        order = torch.arange(len(labels))
        for _ in range(5):
            order = order[torch.randperm(len(order), generator=generator)]
            for start in range(0, len(order), 256):
                batch_ids = order[start:start + 256]
                x = features[batch_ids].cuda(non_blocking=True)
                y = labels[batch_ids].cuda(non_blocking=True)
                previous = previous_ids[batch_ids].cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if mode == "m2":
                    switch, logits = head(x, previous)
                    loss = F.binary_cross_entropy_with_logits(switch, (y != previous).float())
                    loss = loss + F.cross_entropy(logits, y)
                else:
                    loss = F.cross_entropy(head(x), y)
                loss.backward()
                optimizer.step()
        torch.save({"state_dict": head.state_dict(), "mode": mode,
                    "classes": builder.num_size_classes}, OUTPUT / f"{name.lower()}_head.pt")
    atomic_json(OUTPUT / "head_manifest.json", {
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha256(CHECKPOINT),
        "train_windows": TRAIN_WINDOWS, "seed": SEED,
    })
    torch.cuda.empty_cache()


def train_size_statistics():
    counts = Counter()
    op_counts = {0: Counter(), 1: Counter()}
    for row in (DATA / "train_idx.txt").read_text().splitlines():
        raw = np.loadtxt(DATA / row.split()[0], delimiter=",", dtype=np.int64)
        for op, size in raw[:, [1, 3]]:
            counts[int(size)] += 1
            op_counts[int(op)][int(size)] += 1
    return counts, op_counts


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Timestamp", "Type", "Start", "Size", "End"])
        writer.writerows(rows)


def generate_case(group, test_index, seed):
    _, args, builder, model, ddpm = load_model()
    normalizer = ContextFeatureNormalizer(str(DATA), normalize_mode=str(args.normalize_mode))
    rollout = StructuredRolloutDataset(str(DATA), "val_idx.txt", normalizer)
    context_events, raw, _, current_time, warm_len = rollout.build_warm_context(
        test_index, int(args.context_len))
    real = raw[warm_len:warm_len + GEN_LENGTH, :5]
    context = context_events.unsqueeze(0).cuda()
    counts, op_counts = train_size_statistics()
    head = None
    if group in ("M1", "M2"):
        payload = torch.load(OUTPUT / f"{group.lower()}_head.pt", map_location="cuda", weights_only=False)
        head = SizeHead(int(payload["classes"]), payload["mode"]).cuda().eval()
        head.load_state_dict(payload["state_dict"])
    rows = []
    previous_id = int(builder.size_vocab.transform(np.asarray([raw[warm_len - 1, 3]]))[0])
    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(GEN_LENGTH):
            _, condition, _ = model.encode_condition_sequence(context)
            state = _sample_state(
                ddpm, condition, int(args.d_state), "ddim", SAMPLE_STEPS, 0.0
            )
            logits = model.decode_structured(state)
            dt_norm, start_norm, op_ids, size_ids = _decode_ids(logits)
            dt = _denormalize_delta_t(float(dt_norm[0]), normalizer, str(args.normalize_mode))
            decoded = builder.decode_op_size_from_ids(op_ids=op_ids, size_ids=size_ids)
            op = int(decoded["op_type"][0])
            start = float(max(0, np.rint(_denormalize_start_lba(
                float(start_norm[0]), normalizer, str(args.normalize_mode)))))
            if group == "B0":
                size = int(np.rint(decoded["size"][0]))
            elif group == "B1":
                size = op_counts[op].most_common(1)[0][0] if op_counts[op] else counts.most_common(1)[0][0]
            elif group == "M1":
                size_id = int(torch.argmax(head(condition), dim=-1)[0].item())
                size = int(builder.size_vocab.inverse_transform(np.asarray([size_id]))[0])
            else:
                previous = torch.tensor([previous_id], device="cuda")
                switch, size_logits = head(condition, previous)
                if torch.sigmoid(switch)[0].item() < 0.5:
                    size_id = previous_id
                else:
                    logits_np = size_logits[0].float().cpu().numpy()
                    logits_np[previous_id] = -np.inf
                    size_id = int(np.argmax(logits_np))
                size = int(builder.size_vocab.inverse_transform(np.asarray([size_id]))[0])
            size = max(1, size)
            current_time += dt
            rows.append([current_time, op, start, size, start + size])
            next_event = rollout.normalize_generated_event(dt, op, start, size).cuda()
            context = torch.cat([context[:, 1:, :], next_event.view(1, 1, -1)], dim=1)
            previous_id = int(builder.size_vocab.transform(np.asarray([size]))[0])
    output = OUTPUT / "results" / group / str(seed) / f"case-{test_index}"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "generated_1000.csv", rows)
    write_csv(output / "real_tail_1000.csv", real)
    elapsed = time.perf_counter() - start_time
    atomic_json(output / "runtime.json", {
        "generation_seconds": elapsed, "events": GEN_LENGTH,
        "events_per_second": GEN_LENGTH / max(elapsed, 1e-9),
    })
    return output


def score_case(directory, test_index):
    generation = directory.parent
    case = directory.name
    manifest = {
        "config": {"context_len": 1500, "test_idx": "val_idx.txt", "observed_history": False},
        "selected_indices": [test_index],
        "cases": [{"test_index": test_index, "metrics_file": f"{case}/metrics.json"}],
    }
    (generation / "summary.json").write_text(json.dumps(manifest, indent=2))
    return evaluate(DATA, generation, 40, "seconds", "sectors512",
                    generation / "paper-metrics-seconds-sectors.json", "val_idx.txt")


def run_task(group, test_index, seed):
    directory = generate_case(group, test_index, seed)
    return group, test_index, seed, score_case(directory, test_index)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT / "manifest.json", {
        "data": str(DATA), "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256(CHECKPOINT), "groups": GROUPS,
        "cases": list(CASES), "seed": SEED, "gen_length": GEN_LENGTH,
        "ddim_steps": SAMPLE_STEPS, "started_at": datetime.now().astimezone().isoformat(),
    })
    train_heads()
    pending = [(group, case, SEED) for group in GROUPS for case in CASES]
    results, processes = [], {}
    max_concurrency = 2
    high_count = low_count = 0
    samples = []
    started = time.monotonic()
    while pending or futures:
        state = gpu_state()
        samples.append({"time": datetime.now().astimezone().isoformat(timespec="seconds"),
                        **state, "running": len(futures), "pending": len(pending)})
        if state["memory_free"] < GPU_MIN_FREE or state["ram_available"] < RAM_MIN_FREE:
            max_concurrency = 2
            high_count = 0
        elif state["utilization"] >= 80 and state["memory_free"] >= 2048 and state["ram_available"] >= 4096:
            high_count += 1
            if high_count >= 5:
                max_concurrency = min(4, max_concurrency + 1)
                high_count = 0
        elif state["utilization"] < 60 and state["memory_free"] >= 3072 and state["ram_available"] >= 4096:
            low_count += 1
            if low_count >= 8:
                max_concurrency = min(4, max_concurrency + 1)
                low_count = 0
        if state["temperature"] >= 82:
            max_concurrency = max(2, max_concurrency - 1)
        while pending and len(processes) < max_concurrency and time.monotonic() - started < 3300:
            task = pending.pop(0)
            log = OUTPUT / "workers" / f"{task[0]}-{task[1]}-{task[2]}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            stream = log.open("wb")
            process = subprocess.Popen(
                [sys.executable, "-Bu", __file__, "--worker", task[0], str(task[1]), str(task[2])],
                stdout=stream, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                start_new_session=True,
            )
            processes[process] = (task, stream)
        for process in [p for p in processes if p.poll() is not None]:
            task, stream = processes.pop(process)
            stream.close()
            if process.returncode != 0:
                raise RuntimeError(f"worker failed for {task}, see {OUTPUT / 'workers'}")
            result_path = OUTPUT / "results" / task[0] / str(task[2]) / f"case-{task[1]}" / "result.json"
            results.append({"task": task, "result": json.loads(result_path.read_text())})
            atomic_json(OUTPUT / "results.json", {"tasks": results, "gpu_samples": samples})
        atomic_json(OUTPUT / "status.json", {
            "phase": "running" if pending or futures else "complete",
            "max_concurrency": max_concurrency, "pending": len(pending),
            "running": len(processes), "completed": len(results), "gpu": state,
            "elapsed_seconds": time.monotonic() - started,
        })
        if time.monotonic() - started >= 3300:
            break
        time.sleep(1)
    for process, (task, stream) in processes.items():
        process.wait()
        stream.close()
    atomic_json(OUTPUT / "status.json", {"phase": "complete", "completed": len(results),
                                         "gpu_samples": samples})
    print(json.dumps({"completed": len(results), "output": str(OUTPUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
