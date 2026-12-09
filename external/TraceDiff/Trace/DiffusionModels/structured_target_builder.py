import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from Trace.DiffusionModels.structured_discretizers import DeltaTDiscretizer, StartDiscretizer, SizeSupportVocab


def load_index_paths(data_root: str, index_filename: str) -> List[str]:
    idx_path = index_filename if os.path.isabs(index_filename) else os.path.join(data_root, index_filename)
    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"index file not found: {idx_path}")
    paths: List[str] = []
    with open(idx_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            paths.append(line.split()[0])
    if not paths:
        raise ValueError(f"empty index file: {idx_path}")
    return paths


def load_segment_csv(path: str) -> np.ndarray:
    try:
        arr = np.loadtxt(path, delimiter=",", dtype=np.float64)
    except Exception:
        arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 5:
        raise ValueError(f"segment must have at least 5 columns: {path}")
    return arr[:, :5].astype(np.float64, copy=False)


class ContextFeatureNormalizer:
    def __init__(self, data_root: str, normalize_mode: str = "minmax"):
        self.data_root = data_root
        self.normalize_mode = normalize_mode
        stats_path = os.path.join(data_root, "normalization_stats.json")
        if not os.path.exists(stats_path):
            raise FileNotFoundError(f"normalization stats not found: {stats_path}")
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = __import__("json").load(f)

        self.max_time = max(float(stats.get("max_time", 1.0)), 1.0)
        self.max_capacity = max(float(stats.get("max_capacity", 1.0)), 1.0)
        self.max_size = max(float(stats.get("max_size", 1.0)), 1.0)

        self.mean_log_time = float(stats.get("mean_log_time", 0.0))
        self.std_log_time = max(float(stats.get("std_log_time", 1.0)), 1e-8)
        self.mean_log_start = float(stats.get("mean_log_start", 0.0))
        self.std_log_start = max(float(stats.get("std_log_start", 1.0)), 1e-8)
        self.mean_log_size = float(stats.get("mean_log_size", 0.0))
        self.std_log_size = max(float(stats.get("std_log_size", 1.0)), 1e-8)

    def normalize_event_fields(
        self,
        delta_t: np.ndarray,
        op_type: np.ndarray,
        start_lba: np.ndarray,
        size: np.ndarray,
    ) -> np.ndarray:
        delta_t = np.asarray(delta_t, dtype=np.float64)
        op_type = np.asarray(op_type, dtype=np.float64)
        start_lba = np.asarray(start_lba, dtype=np.float64)
        size = np.asarray(size, dtype=np.float64)

        log_dt = np.log1p(np.maximum(delta_t, 0.0))
        log_start = np.log1p(np.maximum(start_lba, 0.0))
        log_size = np.log1p(np.maximum(size, 0.0))

        if self.normalize_mode == "minmax":
            dt_norm = log_dt / np.log1p(self.max_time)
            start_norm = log_start / np.log1p(self.max_capacity)
            size_norm = log_size / np.log1p(self.max_size)
        elif self.normalize_mode == "zscore":
            dt_norm = (log_dt - self.mean_log_time) / self.std_log_time
            start_norm = (log_start - self.mean_log_start) / self.std_log_start
            size_norm = (log_size - self.mean_log_size) / self.std_log_size
        else:
            raise ValueError(f"unsupported normalize_mode: {self.normalize_mode}")

        out = np.stack([dt_norm, np.clip(np.rint(op_type), 0, 1), start_norm, size_norm], axis=1)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32)


class EventTargetBuilder:
    def __init__(
        self,
        dt_bins: int = 256,
        dt_use_log1p: bool = True,
        start_coarse_bins: int = 256,
        start_fine_bins: int = 256,
    ):
        self.dt_discretizer = DeltaTDiscretizer(
            num_bins=int(dt_bins),
            use_log1p=bool(dt_use_log1p),
            strategy="uniform_in_log_space",
        )
        self.start_discretizer = StartDiscretizer(
            coarse_bins=int(start_coarse_bins),
            fine_bins=int(start_fine_bins),
            strategy="uniform_range",
        )
        self.size_vocab = SizeSupportVocab()
        self._fitted = False

    @property
    def num_size_classes(self) -> int:
        return self.size_vocab.num_classes

    def fit(self, train_events: Dict[str, np.ndarray]) -> None:
        delta_t = np.asarray(train_events["delta_t"], dtype=np.float64)
        start_lba = np.asarray(train_events["start_lba"], dtype=np.float64)
        size = np.asarray(train_events["size"], dtype=np.float64)

        self.dt_discretizer.fit(delta_t)
        self.start_discretizer.fit(start_lba)
        self.size_vocab.fit(size)
        self._fitted = True

    def transform_target_events(
        self,
        delta_t: np.ndarray,
        op_type: np.ndarray,
        start_lba: np.ndarray,
        size: np.ndarray,
        timestamp: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        if not self._fitted:
            raise RuntimeError("EventTargetBuilder must be fitted before transform")

        dt = np.asarray(delta_t, dtype=np.float64).reshape(-1)
        op = np.asarray(op_type, dtype=np.float64).reshape(-1)
        st = np.asarray(start_lba, dtype=np.float64).reshape(-1)
        sz = np.asarray(size, dtype=np.float64).reshape(-1)
        ts = None if timestamp is None else np.asarray(timestamp, dtype=np.float64).reshape(-1)

        dt_label = self.dt_discretizer.transform(dt)
        op_label = np.clip(np.rint(op).astype(np.int64), 0, 1)
        size_label = self.size_vocab.transform(sz)
        start_coarse_label, start_fine_label = self.start_discretizer.transform(st)

        labels = {
            "dt_label": dt_label.astype(np.int64),
            "op_label": op_label.astype(np.int64),
            "size_label": size_label.astype(np.int64),
            "start_coarse_label": start_coarse_label.astype(np.int64),
            "start_fine_label": start_fine_label.astype(np.int64),
        }
        continuous = {
            "true_delta_t": np.maximum(dt, 0.0).astype(np.float64),
            "true_start_lba": st.astype(np.float64),
            "true_size": np.maximum(sz, 1.0).astype(np.float64),
            "true_timestamp": np.full_like(dt, np.nan, dtype=np.float64) if ts is None else ts.astype(np.float64),
            "true_end_lba": (st + np.maximum(sz, 1.0)).astype(np.float64),
        }
        return labels, continuous

    def decode_from_ids(
        self,
        dt_ids: Any,
        op_ids: Any,
        size_ids: Any,
        start_coarse_ids: Any,
        start_fine_ids: Any,
    ) -> Dict[str, np.ndarray]:
        dt = self.dt_discretizer.inverse_transform(dt_ids)
        op = np.clip(np.asarray(op_ids, dtype=np.int64).reshape(-1), 0, 1)
        sz = self.size_vocab.inverse_transform(size_ids)
        st = self.start_discretizer.inverse_transform(start_coarse_ids, start_fine_ids)
        end = st + sz
        return {
            "delta_t": np.maximum(dt, 0.0),
            "op_type": op,
            "start_lba": st,
            "size": np.maximum(sz, 1.0),
            "end_lba": end,
        }

    def decode_non_dt_from_ids(
        self,
        op_ids: Any,
        size_ids: Any,
        start_coarse_ids: Any,
        start_fine_ids: Any,
    ) -> Dict[str, np.ndarray]:
        op = np.clip(np.asarray(op_ids, dtype=np.int64).reshape(-1), 0, 1)
        sz = self.size_vocab.inverse_transform(size_ids)
        st = self.start_discretizer.inverse_transform(start_coarse_ids, start_fine_ids)
        end = st + sz
        return {
            "op_type": op,
            "start_lba": st,
            "size": np.maximum(sz, 1.0),
            "end_lba": end,
        }

    def decode_op_size_from_ids(
        self,
        op_ids: Any,
        size_ids: Any,
    ) -> Dict[str, np.ndarray]:
        op = np.clip(np.asarray(op_ids, dtype=np.int64).reshape(-1), 0, 1)
        sz = self.size_vocab.inverse_transform(size_ids)
        return {
            "op_type": op,
            "size": np.maximum(sz, 1.0),
        }

    def to_metadata(self) -> Dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("EventTargetBuilder must be fitted before serialization")
        return {
            "dt_discretizer": self.dt_discretizer.to_dict(),
            "start_discretizer": self.start_discretizer.to_dict(),
            "size_vocab": self.size_vocab.to_dict(),
        }

    @classmethod
    def from_metadata(cls, payload: Dict[str, Any]) -> "EventTargetBuilder":
        obj = cls(
            dt_bins=int(payload["dt_discretizer"]["num_bins"]),
            dt_use_log1p=bool(payload["dt_discretizer"].get("use_log1p", True)),
            start_coarse_bins=int(payload["start_discretizer"]["coarse_bins"]),
            start_fine_bins=int(payload["start_discretizer"]["fine_bins"]),
        )
        obj.dt_discretizer = DeltaTDiscretizer.from_dict(payload["dt_discretizer"])
        obj.start_discretizer = StartDiscretizer.from_dict(payload["start_discretizer"])
        obj.size_vocab = SizeSupportVocab.from_dict(payload["size_vocab"])
        obj._fitted = True
        return obj


class StructuredWindowDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        index_filename: str,
        context_len: int,
        segment_size: int,
        normalizer: ContextFeatureNormalizer,
        target_builder: EventTargetBuilder,
        preload: bool = True,
    ):
        self.data_root = data_root
        self.context_len = int(context_len)
        self.segment_size = int(segment_size)
        self.normalizer = normalizer
        self.target_builder = target_builder
        self.preload = bool(preload)

        self.segment_paths = load_index_paths(data_root, index_filename)
        self._segments: List[Optional[np.ndarray]] = [None] * len(self.segment_paths)
        self._effective_lens: List[int] = [0] * len(self.segment_paths)
        self._windows: List[int] = [0] * len(self.segment_paths)

        for i, rel in enumerate(self.segment_paths):
            full = os.path.join(self.data_root, rel)
            arr = load_segment_csv(full)
            eff_len = int(min(arr.shape[0], self.segment_size))
            n_win = max(0, eff_len - self.context_len)
            self._effective_lens[i] = eff_len
            self._windows[i] = n_win
            if self.preload:
                self._segments[i] = arr

        self._cum_windows = np.cumsum(np.asarray(self._windows, dtype=np.int64))
        self.total_samples = int(self._cum_windows[-1]) if self._cum_windows.size > 0 else 0
        if self.total_samples <= 0:
            raise ValueError("no valid samples after context_len/segment_size slicing")

    def __len__(self) -> int:
        return self.total_samples

    def _get_segment(self, seg_idx: int) -> np.ndarray:
        arr = self._segments[seg_idx]
        if arr is not None:
            return arr
        full = os.path.join(self.data_root, self.segment_paths[seg_idx])
        arr = load_segment_csv(full)
        if self.preload:
            self._segments[seg_idx] = arr
        return arr

    def _locate(self, index: int) -> Tuple[int, int]:
        if index < 0 or index >= self.total_samples:
            raise IndexError(index)
        seg_idx = int(np.searchsorted(self._cum_windows, index, side="right"))
        prev_cum = 0 if seg_idx == 0 else int(self._cum_windows[seg_idx - 1])
        offset = int(index - prev_cum)
        return seg_idx, offset

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        seg_idx, offset = self._locate(index)
        raw = self._get_segment(seg_idx)
        eff_len = self._effective_lens[seg_idx]
        raw = raw[:eff_len]

        tgt_idx = offset + self.context_len
        context = raw[offset:tgt_idx]
        target = raw[tgt_idx]

        ctx_ts = context[:, 0]
        ctx_delta = np.diff(ctx_ts, prepend=ctx_ts[0])
        ctx_delta[0] = 0.0
        ctx_delta = np.maximum(ctx_delta, 0.0)

        context_events = self.normalizer.normalize_event_fields(
            delta_t=ctx_delta,
            op_type=context[:, 1],
            start_lba=context[:, 2],
            size=context[:, 3],
        )

        prev_timestamp = float(context[-1, 0])
        target_delta_t = max(0.0, float(target[0] - prev_timestamp))
        labels, continuous = self.target_builder.transform_target_events(
            delta_t=np.asarray([target_delta_t], dtype=np.float64),
            op_type=np.asarray([target[1]], dtype=np.float64),
            start_lba=np.asarray([target[2]], dtype=np.float64),
            size=np.asarray([target[3]], dtype=np.float64),
            timestamp=np.asarray([target[0]], dtype=np.float64),
        )

        sample = {
            "context_events": torch.from_numpy(context_events).float(),
            "dt_label": torch.tensor(int(labels["dt_label"][0]), dtype=torch.long),
            "op_label": torch.tensor(int(labels["op_label"][0]), dtype=torch.long),
            "size_label": torch.tensor(int(labels["size_label"][0]), dtype=torch.long),
            "start_coarse_label": torch.tensor(int(labels["start_coarse_label"][0]), dtype=torch.long),
            "start_fine_label": torch.tensor(int(labels["start_fine_label"][0]), dtype=torch.long),
            "true_delta_t": torch.tensor(float(continuous["true_delta_t"][0]), dtype=torch.float32),
            "true_start_lba": torch.tensor(float(continuous["true_start_lba"][0]), dtype=torch.float32),
            "true_size": torch.tensor(float(continuous["true_size"][0]), dtype=torch.float32),
            "true_timestamp": torch.tensor(float(continuous["true_timestamp"][0]), dtype=torch.float32),
            "true_end_lba": torch.tensor(float(continuous["true_end_lba"][0]), dtype=torch.float32),
            "prev_timestamp": torch.tensor(prev_timestamp, dtype=torch.float32),
            "previous_start": torch.tensor(float(context[-1, 2]), dtype=torch.float64),
            "true_start_lba_exact": torch.tensor(float(target[2]), dtype=torch.float64),
        }
        return sample


class StructuredRolloutDataset:
    def __init__(
        self,
        data_root: str,
        index_filename: str,
        normalizer: ContextFeatureNormalizer,
    ):
        self.data_root = data_root
        self.normalizer = normalizer
        self.segment_paths = load_index_paths(data_root, index_filename)

    def __len__(self) -> int:
        return len(self.segment_paths)

    def get_raw_segment(self, index: int) -> Tuple[np.ndarray, str]:
        rel = self.segment_paths[index]
        full = os.path.join(self.data_root, rel)
        raw = load_segment_csv(full)
        return raw, full

    def build_warm_context(self, index: int, context_len: int) -> Tuple[torch.Tensor, np.ndarray, str, float, int]:
        raw, full = self.get_raw_segment(index)
        warm_len = min(int(context_len), raw.shape[0])
        if warm_len < 2:
            raise ValueError("warm context must contain at least 2 events")

        context = raw[:warm_len]
        ctx_ts = context[:, 0]
        ctx_delta = np.diff(ctx_ts, prepend=ctx_ts[0])
        ctx_delta[0] = 0.0
        ctx_delta = np.maximum(ctx_delta, 0.0)

        context_events = self.normalizer.normalize_event_fields(
            delta_t=ctx_delta,
            op_type=context[:, 1],
            start_lba=context[:, 2],
            size=context[:, 3],
        )
        prev_timestamp = float(context[-1, 0])
        return torch.from_numpy(context_events).float(), raw, full, prev_timestamp, warm_len

    def normalize_generated_event(self, delta_t: float, op_type: int, start_lba: float, size: float) -> torch.Tensor:
        arr = self.normalizer.normalize_event_fields(
            delta_t=np.asarray([delta_t], dtype=np.float64),
            op_type=np.asarray([op_type], dtype=np.float64),
            start_lba=np.asarray([start_lba], dtype=np.float64),
            size=np.asarray([size], dtype=np.float64),
        )
        return torch.from_numpy(arr[0]).float()
