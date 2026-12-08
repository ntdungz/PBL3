"""RuleBasedWeights: luật Reflection của STR-Agent (mục III-D) chuyển sang trọng số.

- Nghẽn nặng khi  state["queue_mean"] ≥ rule_based.q_hot
              hoặc state["n_hot_sats"] ≥ n_hot_min,  n_hot_min = max(1, round(n_hot_ratio × N_sat)).
- Khi nghẽn nặng: lấy `rule_based.history_epochs` bản ghi gần nhất của `history`; nếu có
  cả luồng delay_sensitive và bandwidth_sensitive (n_flows > 0) và độ trễ mỗi chặng trung
  bình (gộp theo n_flows) của bandwidth_sensitive THẤP HƠN của delay_sensitive, thì
  delay_sensitive dùng tạm bộ trọng số mặc định của bandwidth_sensitive. Ngược lại giữ
  mặc định. Hai loại còn lại luôn dùng mặc định.

N_sat: tổng số vệ tinh của chòm sao = constellation.num_planes × sats_per_plane (không đổi
khi có nút hỏng, giống ngưỡng tuyệt đối của bài gốc). Có thể ghi đè bằng tham số `n_sats`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from core.types import EpochRecord, ServiceRequest, Weights
from weights.base import default_weights, normalize_weights

DS, BW = "delay_sensitive", "bandwidth_sensitive"


@dataclass
class RuleBasedWeights:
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
        return max(1, round(float(self.cfg["rule_based"]["n_hot_ratio"]) * self.total_sats))

    def _per_hop(self, history: list[EpochRecord], service: str) -> float | None:
        """Độ trễ mỗi chặng trung bình (gộp theo n_flows) của `service` trong cửa sổ lịch sử."""
        win = int(self.cfg["rule_based"]["history_epochs"])
        num = den = 0.0
        for rec in history[-win:] if win > 0 else []:
            m = (rec.get("metrics") or {}).get(service)
            if not m or m.get("n_flows", 0) <= 0:
                continue
            num += m["per_hop_delay_ms"] * m["n_flows"]
            den += m["n_flows"]
        return num / den if den > 0 else None

    def decide(self, state: dict, requests: list[ServiceRequest],
               history: list[EpochRecord]) -> tuple[Weights, dict]:
        t0 = time.perf_counter()
        rb = self.cfg["rule_based"]
        w = default_weights(self.cfg)
        q_mean = float(state.get("queue_mean", 0.0))
        n_hot = int(state.get("n_hot_sats", 0))
        q_hot = float(rb["q_hot"])
        congested = q_mean >= q_hot or n_hot >= self.n_hot_min
        cond = (f"queue_mean={q_mean:.2f} (ngưỡng {q_hot:g}), "
                f"n_hot_sats={n_hot} (ngưỡng {self.n_hot_min})")
        switched = False
        if not congested:
            reason = f"không nghẽn nặng: {cond}; giữ mặc định"
        else:
            ds, bw = self._per_hop(history, DS), self._per_hop(history, BW)
            if ds is None or bw is None:
                reason = f"nghẽn nặng: {cond}; thiếu lịch sử của cả hai loại dịch vụ, giữ mặc định"
            elif bw < ds:
                w[DS] = dict(w[BW])
                switched = True
                reason = (f"nghẽn nặng: {cond}; per-hop bw={bw:.2f} ms < ds={ds:.2f} ms "
                          f"→ delay_sensitive dùng trọng số bandwidth_sensitive")
            else:
                reason = f"nghẽn nặng: {cond}; per-hop bw={bw:.2f} ms ≥ ds={ds:.2f} ms, giữ mặc định"
        return normalize_weights(w, self.cfg), {
            "latency_ms": (time.perf_counter() - t0) * 1e3,
            "fallback": False,
            "reasoning": reason,
            "retrieved_ids": [],
            "congested": congested,
            "switched": switched,
        }


__all__ = ["RuleBasedWeights"]
