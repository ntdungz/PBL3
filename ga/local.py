"""Gán tham lam và tìm kiếm cục bộ 1-opt trên `FitnessEvaluator` (dùng chung cho GA lai và baseline).

- `greedy_assign`: xét luồng theo `order`; mỗi luồng chọn ứng viên có J nhỏ nhất trên tập luồng đã gán
  (luồng chưa gán: tốc độ 0, hệ số 0 trong tổng ⇒ không tạo tải, không đóng góp mục tiêu/phạt).
- `local_search`: đổi đường từng luồng nếu J toàn cục giảm > min_improvement, lặp tới khi một vòng không
  đổi được gì hoặc đủ max_passes ⇒ nghiệm tối ưu cục bộ theo phép đổi đường một luồng.
Chỉ phụ thuộc FitnessEvaluator (không import routing/ hay sim/).
"""
from __future__ import annotations

import numpy as np

from ga.scheduler import FitnessEvaluator

ORDERS = ("rate_desc", "rate_asc", "input")


def local_search_params(cfg: dict) -> tuple[str, int, float]:
    """(thứ tự xét luồng, max_passes, min_improvement) từ routing_baselines.*."""
    rb = cfg.get("routing_baselines") or {}
    order = str((rb.get("greedy") or {}).get("order", "rate_desc"))
    if order not in ORDERS:
        raise ValueError(f"routing_baselines.greedy.order phải là một trong {ORDERS}, nhận {order!r}")
    ls = rb.get("local_search") or {}
    return order, int(ls.get("max_passes", 20)), float(ls.get("min_improvement", 1e-9))


def flow_order(ev: FitnessEvaluator, mode: str) -> np.ndarray:
    """Thứ tự xét luồng của Greedy: rate_desc | rate_asc | input (hòa thì giữ thứ tự đầu vào)."""
    if mode == "rate_desc":
        return np.argsort(-ev.rate_flow, kind="stable")
    if mode == "rate_asc":
        return np.argsort(ev.rate_flow, kind="stable")
    if mode == "input":
        return np.arange(ev.n_flows)
    raise ValueError(f"routing_baselines.greedy.order phải là một trong {ORDERS}, nhận {mode!r}")


def _alternatives(genes: np.ndarray, i: int, k: int) -> np.ndarray:
    """k cá thể giống `genes`, chỉ khác gen i = 0..k−1."""
    pop = np.repeat(genes[None, :], k, axis=0)
    pop[:, i] = np.arange(k)
    return pop


def greedy_assign(ev: FitnessEvaluator, order: np.ndarray) -> np.ndarray:
    """Gán tuần tự: luồng order[j] chọn ứng viên có J nhỏ nhất trên tập {order[0..j]}."""
    N = ev.n_flows
    rate0, prio0 = ev.rate_flow, ev.prio
    genes = np.zeros(N, dtype=np.int64)
    mask = np.zeros(N, dtype=float)
    try:
        for i in order:
            mask[i] = 1.0
            ev.rate_flow, ev.prio = rate0 * mask, prio0 * mask
            k = int(ev.n_cand[i])
            if k > 1:
                genes[i] = int(np.argmin(ev.evaluate(_alternatives(genes, i, k))))
    finally:
        ev.rate_flow, ev.prio = rate0, prio0
    return genes


def local_search(ev: FitnessEvaluator, genes: np.ndarray, order: np.ndarray, max_passes: int,
                 min_improvement: float) -> tuple[np.ndarray, int, int]:
    """1-opt: đổi đường từng luồng nếu J toàn cục giảm > min_improvement. Trả (genes, số vòng, số lần đổi)."""
    genes = genes.copy()
    passes = moves = 0
    for _ in range(max(int(max_passes), 0)):
        changed = False
        for i in order:
            k = int(ev.n_cand[i])
            if k < 2:
                continue
            fit = ev.evaluate(_alternatives(genes, i, k))
            b = int(np.argmin(fit))
            if b != genes[i] and fit[b] < fit[genes[i]] - min_improvement:
                genes[i] = b
                moves += 1
                changed = True
        passes += 1
        if not changed:
            break
    return genes, passes, moves


__all__ = ["ORDERS", "flow_order", "greedy_assign", "local_search", "local_search_params"]
