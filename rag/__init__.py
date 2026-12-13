"""Bộ truy xuất RAG trên kho kinh nghiệm mạng (FAISS + chuẩn hóa vector trạng thái)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import faiss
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
    """Chuyển dict trạng thái mạng thành vector đặc trưng số cố định (12 chiều)."""
    vals = [float(state.get(k, 0.0) or 0.0) for k in STATE_NUM_KEYS]
    mix = state.get("service_mix") or {}
    vals.extend(float(mix.get(s, 0.0) or 0.0) for s in SERVICE_TYPES)
    return np.asarray(vals, dtype=np.float32)


def load_kb_entries(kb_dir: str | Path) -> list[dict]:
    """Đọc mọi bản ghi kinh nghiệm từ `*.jsonl` và `*.json` trong `kb_dir`."""
    root = Path(kb_dir)
    if not root.exists():
        return []
    items: list[dict] = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    items.append(json.loads(line))
        elif p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                items.extend(data)
            elif isinstance(data, dict):
                items.append(data)
    return items


class KBRetriever:
    """Truy xuất top-k kinh nghiệm mạng gần nhất bằng FAISS (cosine similarity trên state chuẩn hóa)."""

    def __init__(self, items: Sequence[dict]) -> None:
        self.items: list[dict] = list(items)
        self._index: faiss.IndexFlatIP | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        if self.items:
            mat = np.vstack([state_to_vector(it.get("state") or {}) for it in self.items])
            self._mean = mat.mean(axis=0)
            self._std = np.maximum(mat.std(axis=0), 1e-6)
            normed = self._transform(mat)
            self._index = faiss.IndexFlatIP(normed.shape[1])
            self._index.add(normed)

    @classmethod
    def from_dir(cls, kb_dir: str | Path) -> "KBRetriever":
        return cls(load_kb_entries(kb_dir))

    @classmethod
    def from_cfg(cls, cfg: dict) -> "KBRetriever":
        kb_dir = (cfg.get("rag") or {}).get("kb_dir", "data/kb")
        return cls.from_dir(kb_dir)

    def _transform(self, mat: np.ndarray) -> np.ndarray:
        z = (mat - self._mean) / self._std
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return np.ascontiguousarray(z / norms, dtype=np.float32)

    def retrieve_with_scores(self, state: dict, k: int = 3) -> list[tuple[dict, float]]:
        if not self.items or self._index is None or k <= 0:
            return []
        q = self._transform(state_to_vector(state)[None, :])
        kk = min(int(k), len(self.items))
        scores, idxs = self._index.search(q, kk)
        out: list[tuple[dict, float]] = []
        for idx, sc in zip(idxs[0], scores[0]):
            if 0 <= idx < len(self.items):
                out.append((self.items[int(idx)], float(sc)))
        return out

    def retrieve(self, state: dict, k: int = 3) -> list[dict]:
        """Giao diện `Retriever.retrieve(state, k)` cho `LLMWeights`."""
        return [it for it, _ in self.retrieve_with_scores(state, k)]


def make_retriever(cfg: dict):
    """Tạo bộ truy xuất theo `rag.index` ('faiss' mặc định | 'qdrant')."""
    kind = str((cfg.get("rag") or {}).get("index", "faiss")).lower()
    if kind == "faiss":
        return KBRetriever.from_cfg(cfg)
    if kind == "qdrant":
        from rag.qdrant_store import QdrantRetriever
        return QdrantRetriever.from_cfg(cfg)
    raise ValueError(f"rag.index không hỗ trợ: {kind!r} (chọn faiss | qdrant)")


__all__ = ["KBRetriever", "STATE_NUM_KEYS", "load_kb_entries", "make_retriever", "state_to_vector"]
