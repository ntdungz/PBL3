"""Bộ truy xuất RAG trên kho kinh nghiệm mạng (FAISS / Qdrant)."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import faiss

from rag.vectorizer import STATE_NUM_KEYS, StateVectorizer, state_to_vector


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
        self._vec = StateVectorizer()
        if self.items:
            normed = self._vec.fit_transform(self.items)
            self._index = faiss.IndexFlatIP(normed.shape[1])
            self._index.add(normed)

    @classmethod
    def from_dir(cls, kb_dir: str | Path) -> "KBRetriever":
        return cls(load_kb_entries(kb_dir))

    @classmethod
    def from_cfg(cls, cfg: dict) -> "KBRetriever":
        kb_dir = (cfg.get("rag") or {}).get("kb_dir", "data/kb")
        return cls.from_dir(kb_dir)

    def retrieve_with_scores(self, state: dict, k: int = 3) -> list[tuple[dict, float]]:
        if not self.items or self._index is None or k <= 0:
            return []
        q = self._vec.transform_one(state)[None, :]
        kk = min(int(k), len(self.items))
        scores, idxs = self._index.search(q, kk)
        return [
            (self.items[int(idx)], float(sc))
            for idx, sc in zip(idxs[0], scores[0])
            if 0 <= idx < len(self.items)
        ]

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


__all__ = ["KBRetriever", "STATE_NUM_KEYS", "StateVectorizer", "load_kb_entries", "make_retriever", "state_to_vector"]
