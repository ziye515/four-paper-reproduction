import math
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch


class DeltaTDiscretizer:
    def __init__(self, num_bins: int = 256, use_log1p: bool = True, strategy: str = "uniform_in_log_space"):
        if num_bins <= 1:
            raise ValueError("num_bins must be > 1")
        if strategy != "uniform_in_log_space":
            raise ValueError(f"unsupported strategy: {strategy}")
        self.num_bins = int(num_bins)
        self.use_log1p = bool(use_log1p)
        self.strategy = strategy

        self.min_log = 0.0
        self.max_log = 0.0
        self.bin_edges_log = None
        self._fitted = False

    def _as_numpy(self, values: Any) -> np.ndarray:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        arr = np.asarray(values, dtype=np.float64)
        return arr.reshape(-1)

    def _to_log(self, values: np.ndarray) -> np.ndarray:
        arr = np.maximum(values, 0.0)
        if self.use_log1p:
            arr = np.log1p(arr)
        return arr

    def fit(self, values: np.ndarray) -> None:
        arr = self._as_numpy(values)
        if arr.size == 0:
            raise ValueError("DeltaTDiscretizer.fit got empty values")
        x_log = self._to_log(arr)
        min_log = float(np.min(x_log))
        max_log = float(np.max(x_log))
        if not np.isfinite(min_log) or not np.isfinite(max_log):
            raise ValueError("delta_t values contain non-finite numbers")
        if max_log <= min_log:
            max_log = min_log + 1.0

        self.min_log = min_log
        self.max_log = max_log
        self.bin_edges_log = np.linspace(self.min_log, self.max_log, self.num_bins + 1, dtype=np.float64)
        self._fitted = True

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not self._fitted or self.bin_edges_log is None:
            raise RuntimeError("DeltaTDiscretizer must be fitted before transform")
        arr = self._as_numpy(values)
        x_log = self._to_log(arr)
        ids = np.searchsorted(self.bin_edges_log, x_log, side="right") - 1
        ids = np.clip(ids, 0, self.num_bins - 1)
        return ids.astype(np.int64)

    def inverse_transform(self, bin_ids: Any) -> np.ndarray:
        if not self._fitted or self.bin_edges_log is None:
            raise RuntimeError("DeltaTDiscretizer must be fitted before inverse_transform")
        ids = self._as_numpy(bin_ids).astype(np.int64)
        ids = np.clip(ids, 0, self.num_bins - 1)
        left = self.bin_edges_log[ids]
        right = self.bin_edges_log[ids + 1]
        center = 0.5 * (left + right)
        if self.use_log1p:
            out = np.expm1(center)
        else:
            out = center
        return np.maximum(out, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        if not self._fitted or self.bin_edges_log is None:
            raise RuntimeError("DeltaTDiscretizer must be fitted before serialization")
        return {
            "num_bins": self.num_bins,
            "use_log1p": self.use_log1p,
            "strategy": self.strategy,
            "min_log": self.min_log,
            "max_log": self.max_log,
            "bin_edges_log": self.bin_edges_log.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DeltaTDiscretizer":
        obj = cls(
            num_bins=int(payload["num_bins"]),
            use_log1p=bool(payload.get("use_log1p", True)),
            strategy=str(payload.get("strategy", "uniform_in_log_space")),
        )
        obj.min_log = float(payload["min_log"])
        obj.max_log = float(payload["max_log"])
        obj.bin_edges_log = np.asarray(payload["bin_edges_log"], dtype=np.float64)
        obj._fitted = True
        return obj


class StartDiscretizer:
    def __init__(self, coarse_bins: int = 256, fine_bins: int = 256, strategy: str = "uniform_range"):
        if coarse_bins <= 1:
            raise ValueError("coarse_bins must be > 1")
        if fine_bins <= 1:
            raise ValueError("fine_bins must be > 1")
        if strategy != "uniform_range":
            raise ValueError(f"unsupported strategy: {strategy}")

        self.coarse_bins = int(coarse_bins)
        self.fine_bins = int(fine_bins)
        self.strategy = strategy

        self.start_min = 0.0
        self.start_max = 0.0
        self.coarse_width = 1.0
        self.fine_width = 1.0
        self._fitted = False

    def _as_numpy(self, values: Any) -> np.ndarray:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        arr = np.asarray(values, dtype=np.float64)
        return arr.reshape(-1)

    def fit(self, values: np.ndarray) -> None:
        arr = self._as_numpy(values)
        if arr.size == 0:
            raise ValueError("StartDiscretizer.fit got empty values")
        if not np.all(np.isfinite(arr)):
            raise ValueError("start_lba values contain non-finite numbers")

        self.start_min = float(np.min(arr))
        self.start_max = float(np.max(arr))
        total_range = float(self.start_max - self.start_min + 1.0)
        if total_range <= 0:
            total_range = 1.0

        self.coarse_width = float(max(1.0, math.ceil(total_range / float(self.coarse_bins))))
        self.fine_width = float(self.coarse_width / float(self.fine_bins))
        if self.fine_width < 1.0:
            self.fine_width = 1.0

        self._fitted = True

    def transform(self, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("StartDiscretizer must be fitted before transform")
        arr = self._as_numpy(values)
        coarse_id = np.floor((arr - self.start_min) / max(self.coarse_width, 1.0)).astype(np.int64)
        coarse_id = np.clip(coarse_id, 0, self.coarse_bins - 1)

        coarse_start = self.start_min + coarse_id.astype(np.float64) * self.coarse_width
        local_offset = arr - coarse_start
        fine_id = np.floor(local_offset / max(self.fine_width, 1.0)).astype(np.int64)
        fine_id = np.clip(fine_id, 0, self.fine_bins - 1)
        return coarse_id.astype(np.int64), fine_id.astype(np.int64)

    def inverse_transform(self, coarse_ids: Any, fine_ids: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("StartDiscretizer must be fitted before inverse_transform")
        coarse = self._as_numpy(coarse_ids).astype(np.int64)
        fine = self._as_numpy(fine_ids).astype(np.int64)
        coarse = np.clip(coarse, 0, self.coarse_bins - 1)
        fine = np.clip(fine, 0, self.fine_bins - 1)

        coarse_start = self.start_min + coarse.astype(np.float64) * self.coarse_width
        fine_center = (fine.astype(np.float64) + 0.5) * self.fine_width
        return coarse_start + fine_center

    def to_dict(self) -> Dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("StartDiscretizer must be fitted before serialization")
        return {
            "coarse_bins": self.coarse_bins,
            "fine_bins": self.fine_bins,
            "strategy": self.strategy,
            "start_min": self.start_min,
            "start_max": self.start_max,
            "coarse_width": self.coarse_width,
            "fine_width": self.fine_width,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "StartDiscretizer":
        obj = cls(
            coarse_bins=int(payload["coarse_bins"]),
            fine_bins=int(payload["fine_bins"]),
            strategy=str(payload.get("strategy", "uniform_range")),
        )
        obj.start_min = float(payload["start_min"])
        obj.start_max = float(payload["start_max"])
        obj.coarse_width = float(payload["coarse_width"])
        obj.fine_width = float(payload["fine_width"])
        obj._fitted = True
        return obj


class SizeSupportVocab:
    def __init__(self):
        self.support_values = None
        self._fitted = False

    def _as_numpy(self, values: Any) -> np.ndarray:
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        arr = np.asarray(values, dtype=np.float64)
        return arr.reshape(-1)

    def fit(self, values: np.ndarray) -> None:
        arr = self._as_numpy(values)
        if arr.size == 0:
            raise ValueError("SizeSupportVocab.fit got empty values")
        arr = np.rint(np.maximum(arr, 1.0)).astype(np.int64)
        self.support_values = np.unique(arr)
        self.support_values.sort()
        if self.support_values.size == 0:
            raise ValueError("support_values is empty after fit")
        self._fitted = True

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not self._fitted or self.support_values is None:
            raise RuntimeError("SizeSupportVocab must be fitted before transform")

        arr = self._as_numpy(values)
        arr = np.rint(np.maximum(arr, 1.0)).astype(np.int64)
        support = self.support_values

        right = np.searchsorted(support, arr, side="left")
        right = np.clip(right, 0, support.size - 1)
        left = np.clip(right - 1, 0, support.size - 1)

        left_val = support[left]
        right_val = support[right]
        choose_right = np.abs(arr - right_val) < np.abs(arr - left_val)
        ids = np.where(choose_right, right, left)
        return ids.astype(np.int64)

    def inverse_transform(self, ids: Any) -> np.ndarray:
        if not self._fitted or self.support_values is None:
            raise RuntimeError("SizeSupportVocab must be fitted before inverse_transform")
        idx = self._as_numpy(ids).astype(np.int64)
        idx = np.clip(idx, 0, self.support_values.size - 1)
        return self.support_values[idx].astype(np.float64)

    @property
    def num_classes(self) -> int:
        if not self._fitted or self.support_values is None:
            raise RuntimeError("SizeSupportVocab must be fitted before num_classes")
        return int(self.support_values.size)

    def to_dict(self) -> Dict[str, Any]:
        if not self._fitted or self.support_values is None:
            raise RuntimeError("SizeSupportVocab must be fitted before serialization")
        return {
            "support_values": self.support_values.astype(np.int64).tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SizeSupportVocab":
        obj = cls()
        obj.support_values = np.asarray(payload["support_values"], dtype=np.int64)
        obj.support_values.sort()
        obj._fitted = True
        return obj
