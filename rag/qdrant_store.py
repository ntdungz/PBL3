"""Vector DB backend dùng Qdrant (embedded local disk hoặc Qdrant server URL) cho kho RAG."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag import STATE_NUM_KEYS, load_kb_entries, state_to_vector

STATS_FILE = "scaler_stats.json"


class QdrantRetriever:
    """Truy xuất top-k kinh nghiệm mạng bằng Qdrant Vector DB (production/embedded)."""

    def __init__(
        self,
        *,
        url: str | None = None,
        path: str | Path | None = None,
        collection: str = "core_leo_kb",
    ) -> None:
        self.collection = collection
        self.path = Path(path) if path is not None else None
        if url:
            self.client = QdrantClient(url=url)
        elif self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(self.path))
        else:
            self.client = QdrantClient(":memory:")
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._load_stats()

    def _stats_path(self) -> Path | None:
        return (self.path / STATS_FILE) if self.path is not None else None

    def _save_stats(self) -> None:
        sp = self._stats_path()
        if sp is not None and self._mean is not None and self._std is not None:
            sp.write_text(json.dumps({
                "keys": list(STATE_NUM_KEYS),
                "mean": self._mean.tolist(),
                "std": self._std.tolist(),
            }), encoding="utf-8")

    def _load_stats(self) -> None:
        sp = self._stats_path()
        if sp is not None and sp.exists():
            d = json.loads(sp.read_text(encoding="utf-8"))
            self._mean = np.asarray(d["mean"], dtype=np.float32)
            self._std = np.asarray(d["std"], dtype=np.float32)

    def _transform(self, mat: np.ndarray) -> np.ndarray:
        z = (mat - self._mean) / self._std
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return np.asarray(z / norms, dtype=np.float32)

    def index_items(self, items: Sequence[dict]) -> int:
        """Nạp (hoặc ghi đè) danh sách bản ghi kinh nghiệm vào collection Qdrant."""
        items = list(items)
        if not items:
            return 0
        mat = np.vstack([state_to_vector(it.get("state") or {}) for it in items])
        self._mean = mat.mean(axis=0)
        self._std = np.maximum(mat.std(axis=0), 1e-6)
        self._save_stats()
        vecs = self._transform(mat)
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=int(vecs.shape[1]), distance=Distance.COSINE),
        )
        points = [
            PointStruct(id=i, vector=vecs[i].tolist(), payload=dict(it))
            for i, it in enumerate(items)
        ]
        self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    @classmethod
    def from_cfg(cls, cfg: dict) -> "QdrantRetriever":
        rc = cfg.get("rag") or {}
        url = rc.get("qdrant_url")
        path = rc.get("qdrant_path") or (Path(rc.get("kb_dir", "data/kb")) / "qdrant_db")
        col = str(rc.get("qdrant_collection", "core_leo_kb"))
        ret = cls(url=url, path=None if url else path, collection=col)
        if not ret.client.collection_exists(col) or ret._mean is None:
            entries = load_kb_entries(rc.get("kb_dir", "data/kb"))
            if entries:
                ret.index_items(entries)
        return ret

    def retrieve_with_scores(self, state: dict, k: int = 3) -> list[tuple[dict, float]]:
        if k <= 0 or self._mean is None or not self.client.collection_exists(self.collection):
            return []
        q = self._transform(state_to_vector(state)[None, :])[0].tolist()
        res = self.client.query_points(collection_name=self.collection, query=q, limit=int(k))
        return [(dict(pt.payload or {}), float(pt.score)) for pt in res.points]

    def retrieve(self, state: dict, k: int = 3) -> list[dict]:
        return [it for it, _ in self.retrieve_with_scores(state, k)]

    def close(self) -> None:
        self.client.close()


__all__ = ["QdrantRetriever"]
