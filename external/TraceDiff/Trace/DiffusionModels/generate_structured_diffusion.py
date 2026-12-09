import argparse
import json
import logging
import numbers
import os
import random
import sys
import time
from datetime import datetime
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from Trace.DiffusionModels.diffusionModels.simpleDiffusion.simpleDiffusion import DiffusionModel
from Trace.DiffusionModels.device_ddim import DeviceDDIM
from Trace.DiffusionModels.structured_diffusion_model import StructuredDiffusionModel
from Trace.DiffusionModels.structured_target_builder import (
    ContextFeatureNormalizer,
    EventTargetBuilder,
    StructuredRolloutDataset,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate/evaluate structured diffusion model")

    p.add_argument("--data_root", type=str, default="../../Dataset_new/data_trace_segments_prxy_0/")
    p.add_argument("--test_idx", type=str, default="test_idx.txt")
    p.add_argument("--resume", type=str, required=True)
    p.add_argument("--save_dir", type=str, default="./structured_generation_results")
    p.add_argument("--output_dir", type=str, default="", help="若设置则覆盖 save_dir，用于兼容旧评测组织")

    p.add_argument("--cuda", type=int, default=0)
    p.add_argument("--random_seed", type=int, default=3407)
    p.add_argument("--normalize_mode", type=str, default="minmax", choices=["minmax", "zscore"])

    p.add_argument("--context_len", type=int, default=1500)
    p.add_argument("--gen_length", type=int, default=1000)
    p.add_argument("--test_index", type=int, default=0)

    p.add_argument("--use_all_test_cases", type=int, default=1, choices=[0, 1])
    p.add_argument("--num_test_cases", type=int, default=0, help=">0 时抽取指定数量测试片段")
    p.add_argument("--case_select_mode", type=str, default="first", choices=["first", "random"])

    p.add_argument("--sampler", type=str, default="ddim", choices=["ddpm", "ddim"])
    p.add_argument("--sample_steps", type=int, default=50)
    p.add_argument("--ddim_eta", type=float, default=0.0)
    p.add_argument("--clip_normalized_values", type=int, default=0, choices=[0, 1])
    p.add_argument("--skip_plots", type=int, default=0, choices=[0, 1],
                   help="Save traces and numerical metrics even when diagnostic plots are disabled.")
    p.add_argument("--observed_history", action="store_true",
                   help="Diagnose one-step accuracy by conditioning on the observed history at each step.")

    p.add_argument("--d_state", type=int, default=128)
    p.add_argument("--d_cond", type=int, default=256)
    p.add_argument("--attr_embed_dim", type=int, default=64)
    p.add_argument("--history_layers", type=int, default=2)
    p.add_argument("--dit_depth", type=int, default=6)
    p.add_argument("--relative_address", type=int, choices=[0, 1], default=0)
    p.add_argument("--use_ema", type=int, choices=[0, 1], default=0)
    p.add_argument("--history_grad_checkpoint", type=int, default=1, choices=[0, 1])
    p.add_argument("--history_norm_first", type=int, default=0, choices=[0, 1])

    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--beta_start", type=float, default=1e-4)
    p.add_argument("--beta_end", type=float, default=2e-2)

    p.add_argument("--dt_bins", type=int, default=256)
    p.add_argument("--start_coarse_bins", type=int, default=256)
    p.add_argument("--start_fine_bins", type=int, default=256)

    return p.parse_args()


def setup_logger(save_dir: str) -> Tuple[logging.Logger, str]:
    log_dir = os.path.join(save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"generate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("generate_structured_diffusion"), log_path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(base_dir: str, path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(base_dir, path))


def _sample_state(
    ddpm: DiffusionModel,
    cond_vec: torch.Tensor,
    d_state: int,
    sampler: str,
    sample_steps: int,
    ddim_eta: float,
) -> torch.Tensor:
    shape = (cond_vec.shape[0], int(d_state))
    if sampler == "ddim" and ddim_eta == 0 and cond_vec.is_cuda:
        resident = getattr(ddpm, "_resident_ddim", None)
        if resident is None:
            resident = DeviceDDIM(ddpm, cond_vec, shape, sample_steps)
            ddpm._resident_ddim = resident
            logging.getLogger("generate_structured_diffusion").info(
                "device-resident DDIM validated with %d states, CUDA graph=%s",
                sample_steps, resident.graph is not None,
            )
        return resident.sample(cond_vec)
    if sampler == "ddim":
        samples = ddpm.ddim_sample_loop(
            shape=shape,
            condition=cond_vec,
            sample_steps=max(2, int(sample_steps)),
            eta=float(ddim_eta),
        )
    else:
        samples = ddpm.p_sample_loop(
            shape=shape,
            condition=cond_vec,
            sample_steps=max(2, int(sample_steps)),
        )
    return torch.from_numpy(samples[-1]).to(cond_vec.device).float()


def _decode_ids(logits: Dict[str, torch.Tensor]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dt_pred_norm = logits["dt_pred"].squeeze(-1).detach().float().cpu().numpy().astype(np.float64, copy=False)
    start_pred_norm = logits["start_pred"].squeeze(-1).detach().float().cpu().numpy().astype(np.float64, copy=False)
    op_ids = torch.argmax(logits["op_logits"], dim=-1).detach().cpu().numpy()
    size_ids = torch.argmax(logits["size_logits"], dim=-1).detach().cpu().numpy()
    return dt_pred_norm, start_pred_norm, op_ids, size_ids


def _denormalize_delta_t(dt_pred_norm: float, normalizer: ContextFeatureNormalizer, normalize_mode: str) -> float:
    x = float(dt_pred_norm)
    if normalize_mode == "minmax":
        dt_log = max(x, 0.0) * float(np.log1p(max(float(normalizer.max_time), 1.0)))
    else:
        dt_log = x * float(normalizer.std_log_time) + float(normalizer.mean_log_time)
        dt_log = max(0.0, dt_log)
    dt = float(np.expm1(dt_log))
    if not np.isfinite(dt) or dt < 0.0:
        return 0.0
    return dt


def _denormalize_start_lba(start_pred_norm: float, normalizer: ContextFeatureNormalizer, normalize_mode: str) -> float:
    x = float(start_pred_norm)
    if normalize_mode == "minmax":
        st_log = max(x, 0.0) * float(np.log1p(max(float(normalizer.max_capacity), 1.0)))
    else:
        st_log = x * float(normalizer.std_log_start) + float(normalizer.mean_log_start)
        st_log = max(0.0, st_log)
    st = float(np.expm1(st_log))
    if not np.isfinite(st) or st < 0.0:
        return 0.0
    return st


def _model_args_from_checkpoint(args: argparse.Namespace, ckpt: Dict) -> argparse.Namespace:
    src = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(src, dict):
        return args

    for key in [
        "d_state",
        "d_cond",
        "attr_embed_dim",
        "history_layers",
        "dit_depth",
        "relative_address",
        "history_grad_checkpoint",
        "history_norm_first",
        "timesteps",
        "beta_start",
        "beta_end",
        "dt_bins",
        "start_coarse_bins",
        "start_fine_bins",
        "normalize_mode",
    ]:
        if key in src:
            setattr(args, key, src[key])
    return args


def _rel_mae(real: np.ndarray, pred: np.ndarray, eps: float = 1e-8) -> float:
    real = np.asarray(real, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    den = float(np.mean(np.abs(real)) + eps)
    return float(np.mean(np.abs(real - pred)) / den)


def _stable_nmae(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8, q: int = 10) -> float:

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = float(np.mean(np.abs(y_true - y_pred)))
    scale = max(float(np.mean(np.abs(y_true))), float(np.percentile(np.abs(y_true), q)), eps)
    return float(err / (err + scale))


def _plot_case_curves(real_tail: np.ndarray, gen_rows: np.ndarray, out_path: str) -> None:
    real_tail = np.asarray(real_tail, dtype=np.float64)
    gen_rows = np.asarray(gen_rows, dtype=np.float64)
    n = int(min(real_tail.shape[0], gen_rows.shape[0]))
    if n <= 0:
        return
    real_tail = real_tail[:n]
    gen_rows = gen_rows[:n]
    x = np.arange(n)

    names = ["Timestamp", "Type", "Start", "Size", "End"]
    fig, axes = plt.subplots(5, 1, figsize=(20, 14), sharex=True)

    for i, name in enumerate(names):
        ax = axes[i]
        if i == 1:
            ax.step(x, real_tail[:, i], where="mid", label="Ground Truth", linewidth=1.5)
            ax.step(x, gen_rows[:, i], where="mid", label="Generated", linewidth=1.3, alpha=0.9)
        else:
            ax.plot(x, real_tail[:, i], label="Ground Truth", linewidth=1.5)
            ax.plot(x, gen_rows[:, i], label="Generated", linewidth=1.3, alpha=0.9)
        ax.set_ylabel(name)
        ax.grid(alpha=0.25)
        if i == 0:
            ax.legend(loc="best")

    axes[-1].set_xlabel("Step (0 ~ 999)")
    fig.suptitle("Generated vs Ground Truth (1000-step Horizon)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def _plot_delta_t_curve(real_tail: np.ndarray, gen_rows: np.ndarray, out_path: str, seed_last_ts: float) -> None:
    real_tail = np.asarray(real_tail, dtype=np.float64)
    gen_rows = np.asarray(gen_rows, dtype=np.float64)
    n = int(min(real_tail.shape[0], gen_rows.shape[0]))
    if n <= 0:
        return
    real_tail = real_tail[:n]
    gen_rows = gen_rows[:n]

    real_dt = np.diff(real_tail[:, 0], prepend=float(seed_last_ts))
    gen_dt = np.diff(gen_rows[:, 0], prepend=float(seed_last_ts))

    plt.figure(figsize=(12, 4.5))
    x = np.arange(n)
    plt.plot(x, real_dt, label="real_delta_t", alpha=0.85, linewidth=1.2)
    plt.plot(x, gen_dt, label="gen_delta_t", alpha=0.85, linewidth=1.1)
    plt.xlabel("Step")
    plt.ylabel("delta_t")
    plt.title("Delta_t Comparison")
    plt.grid(alpha=0.25)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def _flatten_numeric_metrics(obj, prefix: str = "", out=None):
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_numeric_metrics(v, key, out)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 0 and all(isinstance(x, numbers.Real) for x in obj):
            for i, v in enumerate(obj):
                key = f"{prefix}.{i}"
                _flatten_numeric_metrics(v, key, out)
    elif isinstance(obj, numbers.Real):
        out.setdefault(prefix, []).append(float(obj))
    return out


def _aggregate_metrics(case_metrics: List[Dict]) -> Dict:
    flat = {}
    for cm in case_metrics:
        _flatten_numeric_metrics(cm, "", flat)

    agg = {}
    for k, arr in flat.items():
        x = np.asarray(arr, dtype=np.float64)
        agg[k] = {
            "mean": float(np.nanmean(x)),
            "std": float(np.nanstd(x)),
            "min": float(np.nanmin(x)),
            "max": float(np.nanmax(x)),
        }
    return agg


def _plot_summary(case_results: List[Dict], out_dir: str) -> None:
    if len(case_results) == 0:
        return

    case_ids = [int(r["case_id"]) for r in case_results]
    dt_nmae = [
        float(r["metrics"]["normalized_mae"]["delta_t"])
        for r in case_results
        if "normalized_mae" in r["metrics"]
    ]
    start_nmae = [
        float(r["metrics"]["normalized_mae"]["start"])
        for r in case_results
        if "normalized_mae" in r["metrics"]
    ]
    size_nmae = [
        float(r["metrics"]["normalized_mae"]["size"])
        for r in case_results
        if "normalized_mae" in r["metrics"]
    ]
    end_nmae = [
        float(r["metrics"]["normalized_mae"]["end"])
        for r in case_results
        if "normalized_mae" in r["metrics"]
    ]
    op_acc = [float(r["metrics"]["op"]["accuracy"]) for r in case_results if "op" in r["metrics"]]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(case_ids, dt_nmae, marker="o", label="delta_t_nmae")
    axes[0].plot(case_ids, start_nmae, marker="o", label="start_nmae")
    axes[0].plot(case_ids, size_nmae, marker="o", label="size_nmae")
    axes[0].plot(case_ids, end_nmae, marker="o", label="end_nmae")
    axes[0].set_ylabel("Normalized Error")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].plot(case_ids, op_acc, marker="o", color="tab:green", label="op_acc")
    axes[1].set_xlabel("case_id")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "summary_case_trends.png"), dpi=220, bbox_inches="tight")
    plt.close()


    box_data = [dt_nmae, start_nmae, size_nmae, end_nmae]
    box_labels = ["dt", "start", "size", "end"]
    plt.figure(figsize=(10, 5.5))
    plt.boxplot(box_data, labels=box_labels, patch_artist=True, showfliers=True)
    plt.grid(axis="y", alpha=0.25)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Normalized Error")
    plt.title("Per-Dimension Normalized Error Boxplot Across Cases")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "summary_mae_boxplot.png"), dpi=220, bbox_inches="tight")
    plt.close()


def _find_eligible_indices(rollout_dataset: StructuredRolloutDataset, context_len: int, gen_length: int, logger: logging.Logger) -> List[int]:
    eligible = []
    for i in tqdm(range(len(rollout_dataset)), desc="筛选可用测试样本", leave=False):
        raw, _ = rollout_dataset.get_raw_segment(i)
        if raw.shape[0] >= int(context_len) + int(gen_length):
            eligible.append(i)
    logger.info("eligible test cases: %d / %d", len(eligible), len(rollout_dataset))
    return eligible


def _select_test_indices(eligible_indices: List[int], args: argparse.Namespace) -> List[int]:
    if len(eligible_indices) == 0:
        raise ValueError("没有满足 context_len + gen_length 的测试样本")

    if int(args.use_all_test_cases) == 1:
        return list(eligible_indices)

    if int(args.num_test_cases) > 0:
        k = min(int(args.num_test_cases), len(eligible_indices))
        if args.case_select_mode == "first":
            return eligible_indices[:k]
        rng = random.Random(int(args.random_seed))
        return sorted(rng.sample(eligible_indices, k))

    idx = int(args.test_index)
    if idx not in set(eligible_indices):
        raise ValueError(
            f"test_index={idx} 不可用（需满足 segment_len >= context_len+gen_length）"
        )
    return [idx]


def _evaluate_case_metrics(real_tail: np.ndarray, gen_rows: np.ndarray, seed_last_ts: float, gen_seconds: float) -> Dict:
    real_tail = np.asarray(real_tail, dtype=np.float64)
    gen_rows = np.asarray(gen_rows, dtype=np.float64)
    n = int(min(real_tail.shape[0], gen_rows.shape[0]))
    if n <= 0:
        return {
            "runtime": {
                "generation_seconds": float(gen_seconds),
                "events_per_second": 0.0,
            },
            "valid": False,
        }

    real_tail = real_tail[:n]
    gen_rows = gen_rows[:n]

    real_ts = real_tail[:, 0]
    gen_ts = gen_rows[:, 0]
    real_dt = np.diff(real_ts, prepend=seed_last_ts)
    gen_dt = np.diff(gen_ts, prepend=seed_last_ts)

    real_op = real_tail[:, 1].astype(np.int64)
    gen_op = gen_rows[:, 1].astype(np.int64)

    real_start = real_tail[:, 2]
    gen_start = gen_rows[:, 2]
    real_size = real_tail[:, 3]
    gen_size = gen_rows[:, 3]
    real_end = real_tail[:, 4]
    gen_end = gen_rows[:, 4]

    nmae = {
        "timestamp": _stable_nmae(real_ts, gen_ts),
        "delta_t": _stable_nmae(real_dt, gen_dt),
        "start": _stable_nmae(real_start, gen_start),
        "size": _stable_nmae(real_size, gen_size),
        "end": _stable_nmae(real_end, gen_end),
    }
    nmae["overall_mean"] = float(np.mean(list(nmae.values())))

    metrics = {

        "normalized_mae": nmae,
        "access_pattern": {
            "op_accuracy": float(np.mean(real_op == gen_op)),
        },
        "timestamp": {
            "mae": float(np.mean(np.abs(real_ts - gen_ts))),
            "rel_mae": _rel_mae(real_ts, gen_ts),
        },
        "delta_t": {
            "mae": float(np.mean(np.abs(real_dt - gen_dt))),
            "rel_mae": _rel_mae(real_dt, gen_dt),
        },
        "start": {
            "mae": float(np.mean(np.abs(real_start - gen_start))),
            "rel_mae": _rel_mae(real_start, gen_start),
        },
        "size": {
            "mae": float(np.mean(np.abs(real_size - gen_size))),
            "rel_mae": _rel_mae(real_size, gen_size),
        },
        "end": {
            "mae": float(np.mean(np.abs(real_end - gen_end))),
            "rel_mae": _rel_mae(real_end, gen_end),
        },
        "op": {
            "accuracy": float(np.mean(real_op == gen_op)),
        },
        "runtime": {
            "generation_seconds": float(gen_seconds),
            "events_per_second": float(n / max(gen_seconds, 1e-9)),
        },
        "valid": True,
    }
    return metrics


def _run_one_case(
    case_id: int,
    test_index: int,
    args: argparse.Namespace,
    model: StructuredDiffusionModel,
    ddpm: DiffusionModel,
    rollout_dataset: StructuredRolloutDataset,
    normalizer: ContextFeatureNormalizer,
    target_builder: EventTargetBuilder,
    device: torch.device,
    output_dir: str,
) -> Dict:
    context_events, raw_segment, seed_path, curr_ts, warm_len = rollout_dataset.build_warm_context(
        index=int(test_index),
        context_len=int(args.context_len),
    )
    context = context_events.unsqueeze(0).to(device)

    seed_last_ts = float(raw_segment[warm_len - 1, 0])
    real_tail = raw_segment[warm_len:warm_len + int(args.gen_length), :5]
    observed_events = None
    if args.observed_history:
        observed_events = normalizer.normalize_event_fields(
            delta_t=np.maximum(np.diff(real_tail[:, 0], prepend=seed_last_ts), 0),
            op_type=real_tail[:, 1],
            start_lba=real_tail[:, 2],
            size=real_tail[:, 3],
        )
        observed_events = torch.from_numpy(observed_events).float().to(device)

    rows = []
    previous_start = float(raw_segment[warm_len - 1, 2])
    t0 = time.perf_counter()
    with torch.no_grad():
        for step in tqdm(range(int(args.gen_length)), desc=f"case{case_id} 生成", leave=False):
            _, cond_vec, _ = model.encode_condition_sequence(context, hidden=None)
            state_sample = _sample_state(
                ddpm=ddpm,
                cond_vec=cond_vec,
                d_state=int(args.d_state),
                sampler=args.sampler,
                sample_steps=int(args.sample_steps),
                ddim_eta=float(args.ddim_eta),
            )
            logits = model.decode_structured(state_sample)
            dt_pred_norm, start_pred_norm, op_ids, size_ids = _decode_ids(logits)
            if args.clip_normalized_values:
                if args.normalize_mode != "minmax":
                    raise ValueError("clip_normalized_values requires minmax normalization")
                dt_pred_norm = np.clip(dt_pred_norm, 0, 1)
                start_pred_norm = np.clip(start_pred_norm, 0, 1)
            decoded = target_builder.decode_op_size_from_ids(
                op_ids=op_ids,
                size_ids=size_ids,
            )

            delta_t = _denormalize_delta_t(
                dt_pred_norm=float(dt_pred_norm[0]),
                normalizer=normalizer,
                normalize_mode=args.normalize_mode,
            )
            op_type = int(decoded["op_type"][0])
            start_lba = float(max(0.0, np.rint(_denormalize_start_lba(
                start_pred_norm=float(start_pred_norm[0]),
                normalizer=normalizer,
                normalize_mode=args.normalize_mode,
            ))))
            size = float(max(1.0, np.rint(decoded["size"][0])))
            if args.relative_address:
                confidence, signed_log = logits["relative_address"][0].float().cpu().tolist()
                if confidence >= 0:
                    delta = np.copysign(np.expm1(min(abs(signed_log), 1.0) * np.log1p(1048576)), signed_log)
                    start_lba = float(max(0.0, np.rint(previous_start + delta)))
                previous_start = (float(raw_segment[warm_len + step, 2])
                                  if observed_events is not None else start_lba)

            curr_ts = curr_ts + delta_t
            end_lba = start_lba + size
            rows.append([curr_ts, op_type, start_lba, size, end_lba])

            if observed_events is None:
                new_context_event = rollout_dataset.normalize_generated_event(
                    delta_t=delta_t,
                    op_type=op_type,
                    start_lba=start_lba,
                    size=size,
                ).to(device)
            else:
                new_context_event = observed_events[step]
            context = torch.cat([context[:, 1:, :], new_context_event.view(1, 1, -1)], dim=1)

    gen_time = time.perf_counter() - t0
    rows_arr = np.asarray(rows, dtype=np.float64)

    case_dir = os.path.join(output_dir, f"case_{case_id}_idx_{int(test_index)}")
    os.makedirs(case_dir, exist_ok=True)

    gen_csv = os.path.join(case_dir, f"generated_{int(args.gen_length)}.csv")
    np.savetxt(
        gen_csv,
        rows_arr,
        delimiter=",",
        fmt="%.0f",
        header="Timestamp,Type,Start,Size,End",
        comments="",
    )

    real_csv = os.path.join(case_dir, f"real_tail_{int(args.gen_length)}.csv")
    np.savetxt(
        real_csv,
        real_tail,
        delimiter=",",
        fmt="%.0f",
        header="Timestamp,Type,Start,Size,End",
        comments="",
    )

    if not args.skip_plots:
        _plot_case_curves(
            real_tail=real_tail,
            gen_rows=rows_arr,
            out_path=os.path.join(case_dir, "compare_5dims.png"),
        )
        _plot_delta_t_curve(
            real_tail=real_tail,
            gen_rows=rows_arr,
            out_path=os.path.join(case_dir, "compare_delta_t.png"),
            seed_last_ts=seed_last_ts,
        )

    metrics = _evaluate_case_metrics(
        real_tail=real_tail,
        gen_rows=rows_arr,
        seed_last_ts=seed_last_ts,
        gen_seconds=gen_time,
    )

    metrics_path = os.path.join(case_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return {
        "case_id": int(case_id),
        "test_index": int(test_index),
        "seed_path": seed_path,
        "case_dir": case_dir,
        "generated_file": gen_csv,
        "real_file": real_csv,
        "metrics_file": metrics_path,
        "metrics": metrics,
    }


def main() -> None:
    args = parse_args()
    args.data_root = resolve_path(current_dir, args.data_root)
    args.resume = resolve_path(current_dir, args.resume)
    args.save_dir = resolve_path(current_dir, args.save_dir)
    if args.output_dir:
        args.output_dir = resolve_path(current_dir, args.output_dir)
        output_dir = args.output_dir
    else:
        output_dir = args.save_dir

    if not os.path.exists(args.resume):
        raise FileNotFoundError(f"checkpoint not found: {args.resume}")

    os.makedirs(output_dir, exist_ok=True)
    logger, log_path = setup_logger(output_dir)

    set_seed(int(args.random_seed))
    device = torch.device(f"cuda:{int(args.cuda)}") if torch.cuda.is_available() else torch.device("cpu")

    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    args = _model_args_from_checkpoint(args, ckpt)

    builder_meta = ckpt.get("builder_metadata")
    if builder_meta is None:
        raise ValueError("checkpoint missing builder_metadata; cannot decode structured outputs")
    target_builder = EventTargetBuilder.from_metadata(builder_meta)

    logger.info("=" * 80)
    logger.info("Structured Diffusion Generate/Eval")
    logger.info("device: %s", device)
    logger.info("checkpoint: %s", args.resume)
    logger.info("output_dir: %s", output_dir)
    logger.info("num_size_classes: %d", target_builder.num_size_classes)
    logger.info("dt_bins: %d", int(args.dt_bins))
    logger.info("start bins: coarse=%d fine=%d", int(args.start_coarse_bins), int(args.start_fine_bins))
    logger.info(
        "sampler: %s, sample_steps: %d, ddim_eta: %.3f",
        args.sampler,
        int(args.sample_steps),
        float(args.ddim_eta),
    )
    logger.info("=" * 80)

    model = StructuredDiffusionModel(
        num_size_classes=int(target_builder.num_size_classes),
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

    ddpm.load_state_dict(ckpt["model_state_dict"], strict=True)
    if args.use_ema:
        ema_state = {key.removeprefix("module."): value for key, value in ckpt["ema_state_dict"].items()
                     if key.startswith("module.")}
        model.load_state_dict(ema_state, strict=True)
    ddpm.eval()

    normalizer = ContextFeatureNormalizer(args.data_root, normalize_mode=args.normalize_mode)
    rollout_dataset = StructuredRolloutDataset(
        data_root=args.data_root,
        index_filename=args.test_idx,
        normalizer=normalizer,
    )

    eligible = _find_eligible_indices(
        rollout_dataset=rollout_dataset,
        context_len=int(args.context_len),
        gen_length=int(args.gen_length),
        logger=logger,
    )
    selected_indices = _select_test_indices(eligible, args)
    logger.info("selected test indices: %s", selected_indices)

    case_results = []
    case_metrics = []
    t_all = time.perf_counter()

    for case_id, idx in enumerate(tqdm(selected_indices, desc="总体进度(案例)", total=len(selected_indices))):
        result = _run_one_case(
            case_id=case_id,
            test_index=int(idx),
            args=args,
            model=model,
            ddpm=ddpm,
            rollout_dataset=rollout_dataset,
            normalizer=normalizer,
            target_builder=target_builder,
            device=device,
            output_dir=output_dir,
        )
        case_results.append(
            {
                "case_id": result["case_id"],
                "test_index": result["test_index"],
                "seed_path": result["seed_path"],
                "metrics_file": os.path.relpath(result["metrics_file"], output_dir),
            }
        )
        case_metrics.append(result["metrics"])

        m = result["metrics"]
        if m.get("valid", False):
            logger.info(
                "[CASE %d] idx=%d | time=%.2fs, speed=%.3f ev/s | ts_MAE=%.3f, dt_MAE=%.3f, start_MAE=%.3f, size_MAE=%.3f, end_MAE=%.3f, op_ACC=%.4f",
                result["case_id"],
                result["test_index"],
                m["runtime"]["generation_seconds"],
                m["runtime"]["events_per_second"],
                m["timestamp"]["mae"],
                m["delta_t"]["mae"],
                m["start"]["mae"],
                m["size"]["mae"],
                m["end"]["mae"],
                m["op"]["accuracy"],
            )
            logger.info(
                "  [REL_MAE] ts=%.4f, dt=%.4f, start=%.4f, size=%.4f, end=%.4f",
                m["timestamp"]["rel_mae"],
                m["delta_t"]["rel_mae"],
                m["start"]["rel_mae"],
                m["size"]["rel_mae"],
                m["end"]["rel_mae"],
            )

    aggregate = _aggregate_metrics(case_metrics)
    summary = {
        "config": vars(args),
        "eligible_indices_count": len(eligible),
        "selected_indices": selected_indices,
        "num_cases": len(case_results),
        "cases": case_results,
        "aggregate_metrics": aggregate,
        "total_elapsed_seconds": float(time.perf_counter() - t_all),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if not args.skip_plots:
        _plot_summary(
            case_results=[
                {"case_id": r["case_id"], "metrics": m}
                for r, m in zip(case_results, case_metrics)
            ],
            out_dir=output_dir,
        )

    logger.info("[SUMMARY] key means")
    for key in [
        "runtime.generation_seconds",
        "runtime.events_per_second",
        "normalized_mae.overall_mean",
        "normalized_mae.delta_t",
        "normalized_mae.start",
        "normalized_mae.size",
        "normalized_mae.end",
        "access_pattern.op_accuracy",
        "timestamp.mae",
        "timestamp.rel_mae",
        "delta_t.mae",
        "delta_t.rel_mae",
        "start.mae",
        "start.rel_mae",
        "size.mae",
        "size.rel_mae",
        "end.mae",
        "end.rel_mae",
        "op.accuracy",
    ]:
        if key in aggregate:
            logger.info("  %s: %.6f", key, aggregate[key]["mean"])

    logger.info("[DONE] summary saved to: %s", summary_path)
    logger.info("log: %s", log_path)


if __name__ == "__main__":
    main()
