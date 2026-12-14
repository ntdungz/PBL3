"""Chuẩn hóa vector đặc trưng trạng thái mạng dùng chung cho FAISS và Qdrant."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from core.types import SERVICE_TYPES

STATE_NUM_KEYS: tuple[str, ...] = (
    "queue_mean",
    "queue_p90",
    "n_hot_sats",
    "n_congested_links",
    "n_low_battery_sats",
    "n_failed_nodes",
    "load_ratio",
    "recent_loss_rate",
    "recent_delay_ms",
)


def state_to_vector(state: dict) -> np.ndarray:
    """Chuyển dict trạng thái mạng thành vector đặc trưng số 12 chiều."""
    vals = [float(state.get(k, 0.0) or 0.0) for k in STATE_NUM_KEYS]
    mix = state.get("service_mix") or {}
    vals.extend(float(mix.get(s, 0.0) or 0.0) for s in SERVICE_TYPES)
    return np.asarray(vals, dtype=np.float32)


class StateVectorizer:
    """Chuẩn hóa z-score + L2-normalize cho tập trạng thái mạng."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None) -> None:
        self.mean = mean
        self.std = std

    @property
    def fitted(self) -> bool:
        return self.mean is not None and self.std is not None

    def fit_transform(self, items: Sequence[dict]) -> np.ndarray:
        mat = np.vstack([state_to_vector(it.get("state") or {}) for it in items])
        self.mean = mat.mean(axis=0)
        self.std = np.maximum(mat.std(axis=0), 1e-6)
        return self.transform(mat)

    def transform(self, mat: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("StateVectorizer chưa được fit")
        z = (mat - self.mean) / self.std
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return np.ascontiguousarray(z / norms, dtype=np.float32)

    def transform_one(self, state: dict) -> np.ndarray:
        return self.transform(state_to_vector(state)[None, :])[0]

    def to_dict(self) -> dict:
        return {
            "keys": list(STATE_NUM_KEYS),
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StateVectorizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
        )


__all__ = ["STATE_NUM_KEYS", "StateVectorizer", "state_to_vector"]
