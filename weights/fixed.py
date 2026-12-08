"""FixedWeights: luôn trả về cfg["weights"]["default"] (GA-Fixed, và trọng số fallback)."""
from __future__ import annotations

import time
from dataclasses import dataclass

from core.types import EpochRecord, ServiceRequest, Weights
from weights.base import default_weights, normalize_weights


@dataclass
class FixedWeights:
    cfg: dict

    def decide(self, state: dict, requests: list[ServiceRequest],
               history: list[EpochRecord]) -> tuple[Weights, dict]:
        t0 = time.perf_counter()
        w = normalize_weights(default_weights(self.cfg), self.cfg)
        return w, {
            "latency_ms": (time.perf_counter() - t0) * 1e3,
            "fallback": False,
            "reasoning": "trọng số cố định (weights.default)",
            "retrieved_ids": [],
        }


__all__ = ["FixedWeights"]
