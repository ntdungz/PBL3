"""KNNWeights: baseline truy xuất trực tiếp từ kho RAG không dùng LLM (CORE-LEO)."""
from __future__ import annotations

import time

from core.types import SERVICE_TYPES, WEIGHT_KEYS, EpochRecord, ServiceRequest, Weights
from rag import KBRetriever, make_retriever
from weights.base import default_weights, fill_missing, normalize_weights


class KNNWeights:
    """Lấy trung bình có trọng số `best_weights` của top-k trạng thái gần nhất trong kho KB."""

    def __init__(self, cfg: dict, retriever: KBRetriever | None = None, *, top_k: int | None = None) -> None:
        self.cfg = cfg
        self.retriever = retriever if retriever is not None else make_retriever(cfg)
        self.top_k = int(top_k if top_k is not None else (cfg.get("knn") or {}).get("top_k", 3))
        self._default = normalize_weights(default_weights(cfg), cfg)

    def decide(self, state: dict, requests: list[ServiceRequest],
               history: list[EpochRecord]) -> tuple[Weights, dict]:
        t0 = time.perf_counter()
        hits = self.retriever.retrieve_with_scores(state, self.top_k)
        valid = [(it, max(0.0, sc) + 1e-6) for it, sc in hits if isinstance(it.get("best_weights"), dict)]
        if not valid:
            return {s: dict(v) for s, v in self._default.items()}, {
                "latency_ms": (time.perf_counter() - t0) * 1e3,
                "fallback": True,
                "reasoning": "KNN fallback: kho KB rỗng hoặc thiếu best_weights",
                "retrieved_ids": [],
            }
        tot_w = sum(w for _, w in valid)
        acc: dict[str, dict[str, float]] = {s: {k: 0.0 for k in WEIGHT_KEYS} for s in SERVICE_TYPES}
        for it, alpha in valid:
            bw = fill_missing(it["best_weights"], self.cfg)
            for s in SERVICE_TYPES:
                for k in WEIGHT_KEYS:
                    acc[s][k] += (alpha / tot_w) * float(bw[s][k])
        w_out = normalize_weights(acc, self.cfg)
        ids = [it.get("id") for it, _ in valid]
        return w_out, {
            "latency_ms": (time.perf_counter() - t0) * 1e3,
            "fallback": False,
            "reasoning": f"KNN trung bình top-{len(valid)} từ kho KB",
            "retrieved_ids": ids,
        }


__all__ = ["KNNWeights"]
