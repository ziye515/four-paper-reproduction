import argparse
import json
import logging
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from Trace.DiffusionModels.diffusionModels.simpleDiffusion.simpleDiffusion import DiffusionModel
from Trace.DiffusionModels.structured_diffusion_model import StructuredDiffusionModel
from Trace.DiffusionModels.structured_target_builder import (
    ContextFeatureNormalizer,
    EventTargetBuilder,
    StructuredWindowDataset,
    load_index_paths,
    load_segment_csv,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train structured diffusion model")

    p.add_argument("--data_root", type=str, default="../../Dataset_new/data_trace_segments_src1_0_0.1/")
    p.add_argument("--train_idx", type=str, default="train_idx.txt")
    p.add_argument("--val_idx", type=str, default="val_idx.txt")
    p.add_argument("--save_dir", type=str, default="./saved_structured_diffusion")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--init_from", type=str, default=None, help="partial init from old checkpoint (shape-compatible only)")

    p.add_argument("--cuda", type=int, default=0)
    p.add_argument("--random_seed", type=int, default=3407)
    p.add_argument("--amp", type=int, default=1, choices=[0, 1])
    p.add_argument("--amp_dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--pause_file", default=None)
    p.add_argument("--epoch_sampling_seed", type=int, default=None)
    p.add_argument("--adjacent_batches", type=int, choices=[0, 1], default=0)
    p.add_argument("--size_weights", default=None)
    p.add_argument("--sampled_size_weight", type=float, default=0.0)
    p.add_argument("--relative_address", type=int, choices=[0, 1], default=0)
    p.add_argument("--temporal_weight", type=float, default=0.0)
    p.add_argument("--ema_decay", type=float, default=0.0)

    p.add_argument("--context_len", type=int, default=1500)
    p.add_argument("--segment_size", type=int, default=2500)
    p.add_argument("--normalize_mode", type=str, default="minmax", choices=["minmax", "zscore"])
    p.add_argument("--dataset_preload", type=int, default=1, choices=[0, 1])
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--train_windows_per_epoch", type=int, default=0,
                   help="uniform samples without replacement per epoch; 0 uses all windows")
    p.add_argument("--validation_windows", type=int, default=0,
                   help="fixed uniform validation subset; 0 uses all windows")
    p.add_argument("--sampled_class_weight", type=float, default=0.0,
                   help="additional classification loss on denoised, rather than clean, latents")

    p.add_argument("--d_state", type=int, default=128)
    p.add_argument("--d_cond", type=int, default=256)
    p.add_argument("--attr_embed_dim", type=int, default=64)
    p.add_argument("--history_layers", type=int, default=2)
    p.add_argument("--dit_depth", type=int, default=6)
    p.add_argument("--history_grad_checkpoint", type=int, default=1, choices=[0, 1])
    p.add_argument("--history_norm_first", type=int, default=0, choices=[0, 1])

    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--beta_start", type=float, default=1e-4)
    p.add_argument("--beta_end", type=float, default=2e-2)

    p.add_argument("--dt_bins", type=int, default=256)
    p.add_argument("--dt_use_log1p", type=int, default=1, choices=[0, 1])
    p.add_argument("--start_coarse_bins", type=int, default=256)
    p.add_argument("--start_fine_bins", type=int, default=256)

    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--schedule_epochs", type=int, default=None,
                   help="Total scheduler horizon when training stops at an intermediate checkpoint")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.999)
    p.add_argument("--adam_eps", type=float, default=1e-8)
    p.add_argument("--warmup_epochs", type=int, default=8)
    p.add_argument("--warmup_start_factor", type=float, default=0.5)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--save_every_n_epochs", type=int, default=10)

    p.add_argument("--w_diff", type=float, default=1.0)
    p.add_argument("--w_dt", type=float, default=1.0)
    p.add_argument("--w_op", type=float, default=1.0)
    p.add_argument("--w_size", type=float, default=1.0)
    p.add_argument("--w_start_coarse", type=float, default=1.0)
    p.add_argument("--w_start_fine", type=float, default=1.0)
    p.add_argument("--train_dt_only", type=int, default=0, choices=[0, 1], help="freeze non-dt branches and optimize timestamp path only")

    return p.parse_args()


def setup_logger(save_dir: str) -> Tuple[logging.Logger, str]:
    log_dir = os.path.join(save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("train_structured_diffusion"), log_path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(base_dir: str, path: str) -> str:
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(base_dir, path))


def build_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, args: argparse.Namespace) -> LambdaLR:
    base_lr = float(args.lr)
    min_lr = float(args.min_lr)
    warmup_epochs = max(int(args.warmup_epochs), 0)
    total_epochs = max(int(args.schedule_epochs or args.epochs), 1)
    start_factor = float(args.warmup_start_factor)
    min_factor = min(max(min_lr / max(base_lr, 1e-12), 0.0), 1.0)

    def lr_lambda(epoch: int) -> float:
        ep = int(epoch)
        if warmup_epochs > 0 and ep < warmup_epochs:
            progress = float(ep + 1) / float(warmup_epochs)
            return start_factor + (1.0 - start_factor) * progress
        remain = max(total_epochs - warmup_epochs, 1)
        p = float(ep - warmup_epochs + 1) / float(remain)
        p = min(max(p, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * p))
        return min_factor + (1.0 - min_factor) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def collect_train_events(
    data_root: str,
    train_idx: str,
    segment_size: int,
) -> Dict[str, np.ndarray]:
    paths = load_index_paths(data_root, train_idx)
    dt_all = []
    op_all = []
    start_all = []
    size_all = []
    ts_all = []

    for rel in tqdm(paths, desc="CollectTrainEvents", leave=False):
        full = os.path.join(data_root, rel)
        raw = load_segment_csv(full)
        raw = raw[: min(raw.shape[0], int(segment_size))]
        if raw.shape[0] <= 0:
            continue
        ts = raw[:, 0]
        op = raw[:, 1]
        st = raw[:, 2]
        sz = raw[:, 3]
        dt = np.diff(ts, prepend=ts[0])
        dt[0] = 0.0
        dt = np.maximum(dt, 0.0)

        dt_all.append(dt.astype(np.float64))
        op_all.append(op.astype(np.float64))
        start_all.append(st.astype(np.float64))
        size_all.append(sz.astype(np.float64))
        ts_all.append(ts.astype(np.float64))

    if not dt_all:
        raise ValueError("no training events collected")

    return {
        "delta_t": np.concatenate(dt_all, axis=0),
        "op_type": np.concatenate(op_all, axis=0),
        "start_lba": np.concatenate(start_all, axis=0),
        "size": np.concatenate(size_all, axis=0),
        "timestamp": np.concatenate(ts_all, axis=0),
    }


def make_model_and_ddpm(args: argparse.Namespace, num_size_classes: int, device: torch.device):
    model = StructuredDiffusionModel(
        num_size_classes=int(num_size_classes),
        d_state=int(args.d_state),
        d_cond=int(args.d_cond),
        d_event=128,
        d_hidden=256,
        history_layers=int(args.history_layers),
        dit_depth=int(args.dit_depth),
        relative_address=bool(args.relative_address),
        history_use_grad_checkpoint=(int(args.history_grad_checkpoint) == 1),
        history_norm_first=(int(args.history_norm_first) == 1),
        dt_bins=int(args.dt_bins),
        start_coarse_bins=int(args.start_coarse_bins),
        start_fine_bins=int(args.start_fine_bins),
        attr_embed_dim=int(args.attr_embed_dim),
    ).to(device)

    ddpm = DiffusionModel(
        schedule_name="linear_beta_schedule",
        timesteps=int(args.timesteps),
        beta_start=float(args.beta_start),
        beta_end=float(args.beta_end),
        denoise_model=model,
    ).to(device)
    return model, ddpm


def _normalize_delta_t_tensor(true_delta_t: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    dt = torch.clamp(true_delta_t.to(torch.float32), min=0.0)
    log_dt = torch.log1p(dt)
    if args.normalize_mode == "minmax":
        scale = max(float(np.log1p(max(float(args.max_time), 1.0))), 1e-8)
        return torch.clamp(log_dt / scale, min=0.0)
    mean = float(args.mean_log_time)
    std = max(float(args.std_log_time), 1e-8)
    return (log_dt - mean) / std


def _denormalize_delta_t_array(dt_pred_norm: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    x = np.asarray(dt_pred_norm, dtype=np.float64)
    if args.normalize_mode == "minmax":
        scale = float(np.log1p(max(float(args.max_time), 1.0)))
        dt_log = np.clip(x, 0.0, None) * scale
    else:
        dt_log = x * float(args.std_log_time) + float(args.mean_log_time)
        dt_log = np.clip(dt_log, 0.0, None)
    dt = np.expm1(dt_log)
    return np.nan_to_num(dt, nan=0.0, posinf=np.finfo(np.float64).max, neginf=0.0)


def _normalize_start_lba_tensor(true_start_lba: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    st = torch.clamp(true_start_lba.to(torch.float32), min=0.0)
    log_st = torch.log1p(st)
    if args.normalize_mode == "minmax":
        scale = max(float(np.log1p(max(float(args.max_capacity), 1.0))), 1e-8)
        return torch.clamp(log_st / scale, min=0.0)
    mean = float(args.mean_log_start)
    std = max(float(args.std_log_start), 1e-8)
    return (log_st - mean) / std


def _denormalize_start_lba_array(start_pred_norm: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    x = np.asarray(start_pred_norm, dtype=np.float64)
    if args.normalize_mode == "minmax":
        scale = float(np.log1p(max(float(args.max_capacity), 1.0)))
        st_log = np.clip(x, 0.0, None) * scale
    else:
        st_log = x * float(args.std_log_start) + float(args.mean_log_start)
        st_log = np.clip(st_log, 0.0, None)
    st = np.expm1(st_log)
    return np.nan_to_num(st, nan=0.0, posinf=np.finfo(np.float64).max, neginf=0.0)


def decode_logits_to_continuous(
    logits: Dict[str, torch.Tensor],
    target_builder: EventTargetBuilder,
    args: argparse.Namespace,
) -> Dict[str, np.ndarray]:
    dt_pred_norm = logits["dt_pred"].squeeze(-1).detach().float().cpu().numpy().astype(np.float64, copy=False)
    dt_values = _denormalize_delta_t_array(dt_pred_norm, args)
    start_pred_norm = logits["start_pred"].squeeze(-1).detach().float().cpu().numpy().astype(np.float64, copy=False)
    start_values = _denormalize_start_lba_array(start_pred_norm, args)
    op_ids = torch.argmax(logits["op_logits"], dim=-1).detach().cpu().numpy()
    size_ids = torch.argmax(logits["size_logits"], dim=-1).detach().cpu().numpy()
    decoded = target_builder.decode_op_size_from_ids(
        op_ids=op_ids,
        size_ids=size_ids,
    )
    decoded["delta_t"] = dt_values.astype(np.float64)
    decoded["start_lba"] = start_values.astype(np.float64)
    return decoded


class AdjacentWindowSampler:
    """Sample whole groups of consecutive targets without crossing trace segments."""

    def __init__(self, dataset, batch_size, windows, generator):
        self.batch_size = batch_size
        self.generator = generator
        self.groups = windows // batch_size
        starts = []
        previous_end = 0
        for end in dataset._cum_windows:
            starts.extend(range(previous_end, int(end) - batch_size + 1, batch_size))
            previous_end = int(end)
        if not (windows > 0 and windows % batch_size == 0 and self.groups <= len(starts)):
            raise ValueError("adjacent batches require enough whole groups of training windows")
        self.starts = starts

    def __len__(self):
        return self.groups * self.batch_size

    def __iter__(self):
        order = torch.randperm(len(self.starts), generator=self.generator)[:self.groups]
        for i in order.tolist():
            start = self.starts[i]
            yield from range(start, start + self.batch_size)


def short_lag_loss(prediction, truth, max_ticks):
    scale = math.log1p(max(max_ticks, 1.0))
    generated = torch.expm1(prediction.float().clamp(0, 1) * scale)

    def correlation(values):
        values = values.float() / max(max_ticks, 1.0)
        centered = values - values.mean()
        centered = centered / centered.detach().abs().amax().clamp_min(1e-6)
        denom = centered.square().sum().clamp_min(1e-6)
        return torch.stack([(centered[lag:] * centered[:-lag]).sum() / denom
                            for lag in (1, 2, 4)])

    return F.smooth_l1_loss(correlation(generated), correlation(truth))


def run_epoch(
    ddpm: DiffusionModel,
    model: StructuredDiffusionModel,
    loader: DataLoader,
    optimizer: AdamW,
    scaler: GradScaler,
    target_builder: EventTargetBuilder,
    args: argparse.Namespace,
    device: torch.device,
    train: bool,
    ema=None,
    size_weights=None,
) -> Dict[str, float]:
    if train:
        ddpm.train()
    else:
        ddpm.eval()

    total_steps = 0
    sample_count = 0

    sums = {
        "total_loss": 0.0,
        "diff_loss": 0.0,
        "dt_reg": 0.0,
        "op_ce": 0.0,
        "size_ce": 0.0,
        "start_coarse_ce": 0.0,
        "start_fine_ce": 0.0,
        "delta_t_abs": 0.0,
        "start_abs": 0.0,
        "size_abs": 0.0,
        "op_correct": 0.0,
        "size_exact": 0.0,
        "start_coarse_correct": 0.0,
        "start_fine_correct": 0.0,
        "derived_end_abs": 0.0,
    }

    pbar = tqdm(loader, desc="Train" if train else "Val", leave=False)
    for batch in pbar:
        context_events = batch["context_events"].to(device)
        labels = {
            "dt_label": batch["dt_label"].to(device),
            "op_label": batch["op_label"].to(device),
            "size_label": batch["size_label"].to(device),
            "start_coarse_label": batch["start_coarse_label"].to(device),
            "start_fine_label": batch["start_fine_label"].to(device),
        }

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with autocast("cuda", dtype=torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16,
                          enabled=(device.type == "cuda" and int(args.amp) == 1)):
                _, cond_vec, _ = model.encode_condition_sequence(context_events, hidden=None)
                true_delta_t = batch["true_delta_t"].to(device)
                true_start_lba = batch["true_start_lba"].to(device)
                true_delta_t_norm = _normalize_delta_t_tensor(true_delta_t, args)
                true_start_norm = _normalize_start_lba_tensor(true_start_lba, args)
                target_state_clean = model.build_target_state(
                    labels,
                    true_delta_t_norm=true_delta_t_norm,
                    true_start_norm=true_start_norm,
                )

                t = torch.randint(0, int(args.timesteps), (target_state_clean.shape[0],), device=device).long()
                noise = torch.randn_like(target_state_clean)
                z_t = ddpm.q_sample(target_state_clean, t, noise)
                pred_noise = model(z_t, t, condition=cond_vec)
                diff_loss = F.mse_loss(pred_noise, noise)

                sqrt_alphas_cumprod_t = torch.sqrt(ddpm.alphas_cumprod[t]).view(-1, 1)
                sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1 - ddpm.alphas_cumprod[t]).view(-1, 1)
                z0_hat = (z_t - sqrt_one_minus_alphas_cumprod_t * pred_noise) / torch.clamp(
                    sqrt_alphas_cumprod_t, min=1e-12
                )
                sampled_logits = model.decode_structured(z0_hat)
                clean_logits = model.decode_structured(target_state_clean)
                dt_reg = F.smooth_l1_loss(sampled_logits["dt_pred"].squeeze(-1), true_delta_t_norm)
                start_reg = F.smooth_l1_loss(sampled_logits["start_pred"].squeeze(-1), true_start_norm)
                op_ce = F.cross_entropy(clean_logits["op_logits"], labels["op_label"])
                size_ce = F.cross_entropy(clean_logits["size_logits"], labels["size_label"], weight=size_weights)
                if args.sampled_size_weight:
                    size_ce = size_ce + args.sampled_size_weight * F.cross_entropy(
                        sampled_logits["size_logits"], labels["size_label"], weight=size_weights)
                if args.sampled_class_weight:
                    op_ce += args.sampled_class_weight * F.cross_entropy(sampled_logits["op_logits"], labels["op_label"])
                    size_ce += args.sampled_class_weight * F.cross_entropy(sampled_logits["size_logits"], labels["size_label"], weight=size_weights)
                if args.relative_address:
                    delta = (batch["true_start_lba_exact"] - batch["previous_start"]).to(device).float()
                    local = delta.abs() <= 1048576
                    signed_log = delta.sign() * torch.log1p(delta.abs().clamp_max(1048576)) / math.log1p(1048576)
                    relative = sampled_logits["relative_address"].float()
                    error = F.smooth_l1_loss(relative[:, 1], signed_log, reduction="none")
                    start_reg = start_reg + F.binary_cross_entropy_with_logits(relative[:, 0], local.float())
                    start_reg = start_reg + (error * local).sum() / local.sum().clamp_min(1)
                start_coarse_ce = start_reg
                start_fine_ce = torch.zeros_like(start_reg)

                total_loss = (
                    float(args.w_diff) * diff_loss
                    + float(args.w_dt) * dt_reg
                    + float(args.w_op) * op_ce
                    + float(args.w_size) * size_ce
                    + float(args.w_start_coarse) * start_reg
                )
                if train and args.temporal_weight:
                    total_loss = total_loss + args.temporal_weight * short_lag_loss(
                        sampled_logits["dt_pred"].squeeze(-1), true_delta_t, args.max_time)

            if train:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(ddpm.parameters(), max_norm=float(args.grad_clip))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(ddpm.parameters(), max_norm=float(args.grad_clip))
                    optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)

        with torch.no_grad():
            decoded = decode_logits_to_continuous(clean_logits, target_builder, args)
            dt_pred_norm = sampled_logits["dt_pred"].squeeze(-1).detach().float().cpu().numpy().astype(np.float64, copy=False)
            decoded["delta_t"] = _denormalize_delta_t_array(dt_pred_norm, args)
            start_pred_norm = sampled_logits["start_pred"].squeeze(-1).detach().float().cpu().numpy().astype(np.float64, copy=False)
            decoded["start_lba"] = _denormalize_start_lba_array(start_pred_norm, args)
            true_dt = batch["true_delta_t"].detach().cpu().numpy().astype(np.float64)
            true_start = batch["true_start_lba"].detach().cpu().numpy().astype(np.float64)
            true_size = batch["true_size"].detach().cpu().numpy().astype(np.float64)
            true_end = batch["true_end_lba"].detach().cpu().numpy().astype(np.float64)

            pred_dt = decoded["delta_t"].astype(np.float64)
            pred_start = decoded["start_lba"].astype(np.float64)
            pred_size = decoded["size"].astype(np.float64)
            pred_end = pred_start + pred_size

            bs = int(true_dt.shape[0])
            sample_count += bs
            total_steps += 1

            sums["total_loss"] += float(total_loss.item())
            sums["diff_loss"] += float(diff_loss.item())
            sums["dt_reg"] += float(dt_reg.item())
            sums["op_ce"] += float(op_ce.item())
            sums["size_ce"] += float(size_ce.item())
            sums["start_coarse_ce"] += float(start_coarse_ce.item())
            sums["start_fine_ce"] += float(start_fine_ce.item())

            sums["delta_t_abs"] += float(np.sum(np.abs(pred_dt - true_dt)))
            sums["start_abs"] += float(np.sum(np.abs(pred_start - true_start)))
            sums["size_abs"] += float(np.sum(np.abs(pred_size - true_size)))
            sums["derived_end_abs"] += float(np.sum(np.abs(pred_end - true_end)))

            pred_op = torch.argmax(clean_logits["op_logits"], dim=-1)
            pred_size_id = torch.argmax(clean_logits["size_logits"], dim=-1)

            sums["op_correct"] += float(torch.sum(pred_op == labels["op_label"]).item())
            sums["size_exact"] += float(np.sum(np.rint(pred_size).astype(np.int64) == np.rint(true_size).astype(np.int64)))

            if total_steps > 0:
                pbar.set_postfix({
                    "total": f"{sums['total_loss'] / total_steps:.5f}",
                    "diff": f"{sums['diff_loss'] / total_steps:.5f}",
                    "dt_reg": f"{sums['dt_reg'] / total_steps:.5f}",
                    "op_acc": f"{sums['op_correct'] / max(sample_count, 1):.4f}",
                })

    if total_steps <= 0 or sample_count <= 0:
        return {
            "total_loss": 0.0,
            "diff_loss": 0.0,
            "dt_reg": 0.0,
            "op_ce": 0.0,
            "size_ce": 0.0,
            "start_coarse_ce": 0.0,
            "start_fine_ce": 0.0,
            "delta_t_mae": 0.0,
            "start_lba_mae": 0.0,
            "size_mae": 0.0,
            "op_acc": 0.0,
            "size_exact_acc": 0.0,
            "start_coarse_acc": 0.0,
            "start_fine_acc": 0.0,
            "derived_end_mae": 0.0,
        }

    return {
        "total_loss": sums["total_loss"] / total_steps,
        "diff_loss": sums["diff_loss"] / total_steps,
        "dt_reg": sums["dt_reg"] / total_steps,
        "op_ce": sums["op_ce"] / total_steps,
        "size_ce": sums["size_ce"] / total_steps,
        "start_coarse_ce": sums["start_coarse_ce"] / total_steps,
        "start_fine_ce": sums["start_fine_ce"] / total_steps,
        "delta_t_mae": sums["delta_t_abs"] / sample_count,
        "start_lba_mae": sums["start_abs"] / sample_count,
        "size_mae": sums["size_abs"] / sample_count,
        "op_acc": sums["op_correct"] / sample_count,
        "size_exact_acc": sums["size_exact"] / sample_count,
        "start_coarse_acc": sums["start_coarse_correct"] / sample_count,
        "start_fine_acc": sums["start_fine_correct"] / sample_count,
        "derived_end_mae": sums["derived_end_abs"] / sample_count,
    }


def make_checkpoint_payload(
    epoch: int,
    ddpm: DiffusionModel,
    optimizer: AdamW,
    scheduler: LambdaLR,
    best_val_loss: float,
    target_builder: EventTargetBuilder,
    args: argparse.Namespace,
    train_metrics: Dict[str, float],
    val_metrics: Dict[str, float],
) -> Dict[str, Any]:
    builder_meta = target_builder.to_metadata()
    return {
        "epoch": int(epoch),
        "model_state_dict": ddpm.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": float(best_val_loss),
        "builder_metadata": builder_meta,
        "size_support_values": builder_meta["size_vocab"]["support_values"],
        "dt_discretizer_config": builder_meta["dt_discretizer"],
        "start_discretizer_config": builder_meta["start_discretizer"],
        "args": dict(vars(args)),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def load_checkpoint(
    path: str,
    ddpm: DiffusionModel,
    optimizer: AdamW,
    scheduler: LambdaLR,
    device: torch.device,
) -> Tuple[int, float, Dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    ddpm.load_state_dict(ckpt["model_state_dict"], strict=True)
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_epoch = int(ckpt.get("epoch", -1)) + 1
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    return start_epoch, best_val_loss, ckpt


def load_partial_checkpoint_weights(
    path: str,
    ddpm: DiffusionModel,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    src_state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(src_state, dict):
        raise ValueError(f"invalid checkpoint state for partial load: {path}")

    cur_state = ddpm.state_dict()
    matched = {}
    skipped_shape = []
    skipped_missing = []
    for k, v in src_state.items():
        if k not in cur_state:
            skipped_missing.append(k)
            continue
        if tuple(cur_state[k].shape) != tuple(v.shape):
            skipped_shape.append((k, tuple(v.shape), tuple(cur_state[k].shape)))
            continue
        matched[k] = v

    missing, unexpected = ddpm.load_state_dict(matched, strict=False)
    logger.info(
        "partial init loaded=%d, skipped_shape=%d, skipped_missing=%d, missing_after_load=%d, unexpected=%d",
        len(matched),
        len(skipped_shape),
        len(skipped_missing),
        len(missing),
        len(unexpected),
    )
    if skipped_shape:
        logger.info("partial init skipped shape examples: %s", skipped_shape[:5])
    return ckpt if isinstance(ckpt, dict) else {}


def configure_trainable_params(ddpm: DiffusionModel, args: argparse.Namespace, logger: logging.Logger) -> None:
    if int(args.train_dt_only) != 1:
        return

    for _, p in ddpm.named_parameters():
        p.requires_grad = False

    allow_prefix = [
        "denoise_model.history.",
        "denoise_model.denoiser.",
        "denoise_model.target_state_builder.dt_proj.",
        "denoise_model.structured_heads.shared.",
        "denoise_model.structured_heads.dt_head.",
    ]
    for n, p in ddpm.named_parameters():
        if any(n.startswith(pref) for pref in allow_prefix):
            p.requires_grad = True


    args.w_op = 0.0
    args.w_size = 0.0
    args.w_start_coarse = 0.0
    args.w_start_fine = 0.0
    logger.info(
        "train_dt_only enabled: freeze non-dt params, set w_op=w_size=w_start_coarse=w_start_fine=0.0"
    )

def save_builder_metadata(save_dir: str, target_builder: EventTargetBuilder) -> str:
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "discretizers_metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(target_builder.to_metadata(), f, indent=2)
    return path


def publish_checkpoint(payload, path):
    path = Path(path)
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)


def main() -> None:
    args = parse_args()
    if args.schedule_epochs is not None and args.schedule_epochs < args.epochs:
        raise ValueError("the scheduler horizon must cover all requested epochs")

    args.data_root = resolve_path(current_dir, args.data_root)
    args.save_dir = resolve_path(current_dir, args.save_dir)
    if args.resume:
        args.resume = resolve_path(current_dir, args.resume)
    if args.init_from:
        args.init_from = resolve_path(current_dir, args.init_from)

    os.makedirs(args.save_dir, exist_ok=True)
    logger, log_path = setup_logger(args.save_dir)

    set_seed(int(args.random_seed))
    device = torch.device(f"cuda:{int(args.cuda)}") if torch.cuda.is_available() else torch.device("cpu")
    if args.amp and args.amp_dtype == "bf16":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("BF16 autocast requires a CUDA device with native BF16 support")
    if args.pause_file and args.schedule_epochs is None:
        raise ValueError("--pause_file requires --schedule_epochs to preserve all resume state")

    logger.info("=" * 80)
    logger.info("Structured Diffusion Training")
    logger.info(f"device: {device}")
    for k, v in vars(args).items():
        logger.info(f"arg {k}: {v}")
    logger.info("=" * 80)

    target_builder = None
    builder_ckpt_meta = None
    if args.resume and os.path.exists(args.resume):
        builder_ckpt_meta = torch.load(args.resume, map_location="cpu", weights_only=False)
        meta = builder_ckpt_meta.get("builder_metadata")
        if meta is not None:
            target_builder = EventTargetBuilder.from_metadata(meta)
            logger.info("loaded discretizers from checkpoint metadata")
    elif args.init_from and os.path.exists(args.init_from):
        builder_ckpt_meta = torch.load(args.init_from, map_location="cpu", weights_only=False)
        meta = builder_ckpt_meta.get("builder_metadata") if isinstance(builder_ckpt_meta, dict) else None
        if meta is not None:
            target_builder = EventTargetBuilder.from_metadata(meta)
            logger.info("loaded discretizers from init checkpoint metadata")

    if target_builder is None:
        logger.info("fitting discretizers from training events ...")
        train_events = collect_train_events(args.data_root, args.train_idx, args.segment_size)
        target_builder = EventTargetBuilder(
            dt_bins=int(args.dt_bins),
            dt_use_log1p=(int(args.dt_use_log1p) == 1),
            start_coarse_bins=int(args.start_coarse_bins),
            start_fine_bins=int(args.start_fine_bins),
        )
        target_builder.fit(train_events)

    logger.info(
        "discretizers: dt_bins=%d, size_classes=%d, start_coarse_bins=%d, start_fine_bins=%d",
        int(args.dt_bins),
        int(target_builder.num_size_classes),
        int(args.start_coarse_bins),
        int(args.start_fine_bins),
    )

    normalizer = ContextFeatureNormalizer(args.data_root, normalize_mode=args.normalize_mode)
    args.max_time = float(normalizer.max_time)
    args.max_capacity = float(normalizer.max_capacity)
    args.mean_log_time = float(normalizer.mean_log_time)
    args.std_log_time = float(normalizer.std_log_time)
    args.mean_log_start = float(normalizer.mean_log_start)
    args.std_log_start = float(normalizer.std_log_start)
    train_dataset = StructuredWindowDataset(
        data_root=args.data_root,
        index_filename=args.train_idx,
        context_len=args.context_len,
        segment_size=args.segment_size,
        normalizer=normalizer,
        target_builder=target_builder,
        preload=(int(args.dataset_preload) == 1),
    )
    val_dataset = StructuredWindowDataset(
        data_root=args.data_root,
        index_filename=args.val_idx,
        context_len=args.context_len,
        segment_size=args.segment_size,
        normalizer=normalizer,
        target_builder=target_builder,
        preload=(int(args.dataset_preload) == 1),
    )

    train_sampler = None
    sampling_generator = torch.Generator() if args.epoch_sampling_seed is not None else None
    if args.adjacent_batches:
        if sampling_generator is None:
            raise ValueError("adjacent batches require --epoch_sampling_seed")
        train_sampler = AdjacentWindowSampler(train_dataset, args.batch_size, args.train_windows_per_epoch, sampling_generator)
    elif 0 < args.train_windows_per_epoch < len(train_dataset):
        train_sampler = RandomSampler(train_dataset, replacement=False,
                                      num_samples=args.train_windows_per_epoch, generator=sampling_generator)
    if 0 < args.validation_windows < len(val_dataset):
        rng = np.random.default_rng(args.random_seed + 1)
        selected = rng.choice(len(val_dataset), args.validation_windows, replace=False)
        val_dataset = Subset(val_dataset, np.sort(selected).tolist())
    logger.info("windows per epoch: training=%d validation=%d",
                len(train_sampler) if train_sampler is not None else len(train_dataset), len(val_dataset))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(args.batch_size),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        generator=sampling_generator,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    model, ddpm = make_model_and_ddpm(args, target_builder.num_size_classes, device)
    if args.temporal_weight and (not args.adjacent_batches or args.batch_size < 5 or args.normalize_mode != "minmax"):
        raise ValueError("temporal loss requires adjacent batches of at least five with minmax normalization")
    size_weights = None
    if args.size_weights:
        weights = json.loads(Path(args.size_weights).read_text())
        if weights["support_values"] != target_builder.size_vocab.support_values.tolist():
            raise ValueError("size weight vocabulary does not match the checkpoint")
        size_weights = torch.tensor(weights["weights"], dtype=torch.float32, device=device)
    logger.info("model:\n%s", model)
    logger.info("total params: %d", sum(p.numel() for p in ddpm.parameters()))

    if args.resume and args.init_from:
        logger.info("both --resume and --init_from provided; --init_from will be ignored")

    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume and os.path.exists(args.resume) and int(args.train_dt_only) == 1:
        logger.info("partial-loading model weights from resume for dt-only finetune: %s", args.resume)
        _ = load_partial_checkpoint_weights(args.resume, ddpm, device, logger)
        logger.info("dt-only mode starts from epoch 0 with fresh optimizer/scheduler")
    elif args.init_from and os.path.exists(args.init_from):
        logger.info("partial init from: %s", args.init_from)
        _ = load_partial_checkpoint_weights(args.init_from, ddpm, device, logger)

    configure_trainable_params(ddpm, args, logger)
    trainable_params = [p for p in ddpm.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise RuntimeError("no trainable parameters after configure_trainable_params")
    logger.info(
        "trainable params: %d / %d",
        sum(p.numel() for p in trainable_params),
        sum(p.numel() for p in ddpm.parameters()),
    )

    optimizer = AdamW(
        trainable_params,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        betas=(float(args.adam_beta1), float(args.adam_beta2)),
        eps=float(args.adam_eps),
    )
    scheduler = build_warmup_cosine_scheduler(optimizer, args)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda" and int(args.amp) == 1 and args.amp_dtype == "fp16"))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)) if args.ema_decay else None

    if args.resume and os.path.exists(args.resume) and int(args.train_dt_only) != 1:
        logger.info("loading checkpoint: %s", args.resume)
        start_epoch, best_val_loss, checkpoint = load_checkpoint(args.resume, ddpm, optimizer, scheduler, device)
        if ema is not None:
            ema.load_state_dict(checkpoint["ema_state_dict"])
        if args.schedule_epochs is not None:
            old_args = checkpoint["args"]
            old_horizon = old_args.get("schedule_epochs") or old_args["epochs"]
            if old_horizon != args.schedule_epochs:
                previous_lr = optimizer.param_groups[0]["lr"]
                current_lrs = [base_lr * schedule(scheduler.last_epoch)
                               for base_lr, schedule in zip(scheduler.base_lrs, scheduler.lr_lambdas)]
                for group, lr in zip(optimizer.param_groups, current_lrs):
                    group["lr"] = lr
                logger.info("extended cosine schedule from %d to %d epochs: lr %.3e -> %.3e",
                            old_horizon, args.schedule_epochs, previous_lr, current_lrs[0])
            if "random_state" in checkpoint:
                random_state = checkpoint["random_state"]
                random.setstate(random_state["python"])
                np.random.set_state(random_state["numpy"])
                torch.set_rng_state(random_state["torch"].cpu())
                if device.type == "cuda":
                    torch.cuda.set_rng_state(random_state["cuda"].cpu(), device=device)
                if scaler.is_enabled():
                    scaler.load_state_dict(checkpoint["scaler_state_dict"])
            else:
                set_seed(int(args.random_seed) + start_epoch)
                logger.info("legacy checkpoint resumes with seed %d", int(args.random_seed) + start_epoch)
            del checkpoint
        logger.info("resume from epoch=%d, best_val_loss=%.6f", start_epoch, best_val_loss)

    if args.schedule_epochs is not None and start_epoch >= args.epochs:
        raise ValueError("requested stage is already covered by the resume checkpoint")

    discretizer_meta_path = save_builder_metadata(args.save_dir, target_builder)
    logger.info("saved discretizer metadata: %s", discretizer_meta_path)

    train_start = time.time()
    for epoch in range(start_epoch, int(args.epochs)):
        epoch_t0 = time.time()
        if sampling_generator is not None:
            sampling_generator.manual_seed(args.epoch_sampling_seed + epoch)

        train_metrics = run_epoch(
            ddpm=ddpm,
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            target_builder=target_builder,
            args=args,
            device=device,
            train=True,
            ema=ema,
            size_weights=size_weights,
        )
        val_metrics = run_epoch(
            ddpm=ddpm,
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            scaler=None,
            target_builder=target_builder,
            args=args,
            device=device,
            train=False,
            size_weights=size_weights,
        )

        scheduler.step()
        lr_now = float(optimizer.param_groups[0]["lr"])
        elapsed = time.time() - epoch_t0

        logger.info("-" * 80)
        logger.info(
            "Epoch %03d | %.1fs | lr=%.3e | "
            "Train total=%.6f diff=%.6f dt_reg=%.6f start_reg=%.6f op_ce=%.6f size_ce=%.6f | "
            "Val total=%.6f diff=%.6f dt_reg=%.6f start_reg=%.6f op_ce=%.6f size_ce=%.6f",
            epoch,
            elapsed,
            lr_now,
            train_metrics["total_loss"],
            train_metrics["diff_loss"],
            train_metrics["dt_reg"],
            train_metrics["start_coarse_ce"],
            train_metrics["op_ce"],
            train_metrics["size_ce"],
            val_metrics["total_loss"],
            val_metrics["diff_loss"],
            val_metrics["dt_reg"],
            val_metrics["start_coarse_ce"],
            val_metrics["op_ce"],
            val_metrics["size_ce"],
        )
        logger.info(
            "Val metrics | dt_mae=%.6f start_mae=%.6f size_mae=%.6f op_acc=%.6f "
            "size_exact=%.6f derived_end_mae=%.6f",
            val_metrics["delta_t_mae"],
            val_metrics["start_lba_mae"],
            val_metrics["size_mae"],
            val_metrics["op_acc"],
            val_metrics["size_exact_acc"],
            val_metrics["derived_end_mae"],
        )

        improved = val_metrics["total_loss"] < best_val_loss
        if improved:
            best_val_loss = float(val_metrics["total_loss"])
        payload = make_checkpoint_payload(
            epoch=epoch,
            ddpm=ddpm,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_loss=best_val_loss,
            target_builder=target_builder,
            args=args,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        )
        if args.schedule_epochs is not None:
            payload["random_state"] = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            payload["scaler_state_dict"] = scaler.state_dict()
        if ema is not None:
            payload["ema_state_dict"] = ema.state_dict()

        paused = args.pause_file and Path(args.pause_file).exists() and epoch + 1 < args.epochs
        if (epoch + 1) % int(args.save_every_n_epochs) == 0 or paused:
            ckpt_path = os.path.join(args.save_dir, f"checkpoint_epoch_{epoch}.pth")
            publish_checkpoint(payload, ckpt_path)
            logger.info("saved checkpoint: %s", ckpt_path)

        if improved:
            best_path = os.path.join(args.save_dir, "best_model.pth")
            publish_checkpoint(payload, best_path)
            logger.info("updated best model: epoch=%d val_total=%.6f", epoch, best_val_loss)
        if paused:
            logger.info("paused after epoch %d", epoch + 1)
            raise SystemExit(75)

    final_path = os.path.join(args.save_dir, "final_model.pth")
    final_payload = make_checkpoint_payload(
        epoch=int(args.epochs) - 1,
        ddpm=ddpm,
        optimizer=optimizer,
        scheduler=scheduler,
        best_val_loss=best_val_loss,
        target_builder=target_builder,
        args=args,
        train_metrics={},
        val_metrics={},
    )
    if args.schedule_epochs is not None:
        final_payload["random_state"] = payload["random_state"]
        final_payload["scaler_state_dict"] = payload["scaler_state_dict"]
    if ema is not None:
        final_payload["ema_state_dict"] = ema.state_dict()
    publish_checkpoint(final_payload, final_path)

    logger.info("=" * 80)
    logger.info("training done in %.2f hours", (time.time() - train_start) / 3600.0)
    logger.info("best_val_loss=%.6f", best_val_loss)
    logger.info("best_model=%s", os.path.join(args.save_dir, "best_model.pth"))
    logger.info("final_model=%s", final_path)
    logger.info("log=%s", log_path)


if __name__ == "__main__":
    main()
