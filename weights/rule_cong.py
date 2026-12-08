"""RuleCongWeights (GA-Rule-Cong): luật viết tay "mạng nghẽn thì ưu tiên tránh nghẽn".

Phát hiện nghẽn giống RuleBasedWeights (STR-Agent):
    state["queue_mean"] ≥ rule_cong.q_hot
    hoặc state["n_hot_sats"] ≥ max(1, round(rule_cong.n_hot_ratio × N_sat))
    hoặc (nếu rule_cong.load_ratio khác null) state["load_ratio"] ≥ rule_cong.load_ratio.
Khi nghẽn: cộng `rule_cong.congestion_boost` vào trọng số congestion của MỌI loại dịch vụ
(trên bộ mặc định), rồi `normalize_weights` (đưa về tổng 1 và kẹp [w_min, w_max]).
Không nghẽn: trả bộ mặc định.

Đây là baseline "luật hợp lý" mà bộ sinh trọng số bằng LLM phải thắng.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from core.types import SERVICE_TYPES, EpochRecord, ServiceRequest, Weights
from weights.base import default_weights, normalize_weights


@dataclass
class RuleCongWeights:
    cfg: dict
    n_sats: int | None = None

    @property
    def total_sats(self) -> int:
        if self.n_sats is not None:
            return int(self.n_sats)
        c = self.cfg["constellation"]
        return int(c["num_planes"]) * int(c["sats_per_plane"])

    @property
    def n_hot_min(self) -> int:
        return max(1, round(float(self.cfg["rule_cong"]["n_hot_ratio"]) * self.total_sats))

    def is_congested(self, state: dict) -> tuple[bool, str]:
        """(nghẽn?, mô tả điều kiện)."""
        rc = self.cfg["rule_cong"]
        q_mean = float(state.get("queue_mean", 0.0))
        n_hot = int(state.get("n_hot_sats", 0))
        lr = float(state.get("load_ratio", 0.0))
        q_hot = float(rc["q_hot"])
        lr_thr = rc.get("load_ratio")
        hit = q_mean >= q_hot or n_hot >= self.n_hot_min
        cond = f"queue_mean={q_mean:.2f} (ngưỡng {q_hot:g}), n_hot_sats={n_hot} (ngưỡng {self.n_hot_min})"
        if lr_thr is not None:
            hit = hit or lr >= float(lr_thr)
            cond += f", load_ratio={lr:.3f} (ngưỡng {float(lr_thr):g})"
        return hit, cond

    def decide(self, state: dict, requests: list[ServiceRequest],
               history: list[EpochRecord]) -> tuple[Weights, dict]:
        t0 = time.perf_counter()
        w = default_weights(self.cfg)
        congested, cond = self.is_congested(state)
        if congested:
            boost = float(self.cfg["rule_cong"]["congestion_boost"])
            for s in SERVICE_TYPES:
                w[s]["congestion"] += boost
            reason = f"nghẽn: {cond}; congestion +{boost:g} cho mọi dịch vụ"
        else:
            reason = f"không nghẽn: {cond}; giữ mặc định"
        return normalize_weights(w, self.cfg), {
            "latency_ms": (time.perf_counter() - t0) * 1e3,
            "fallback": False,
            "reasoning": reason,
            "retrieved_ids": [],
            "congested": congested,
        }


__all__ = ["RuleCongWeights"]
