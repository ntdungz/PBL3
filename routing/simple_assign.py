"""Baseline gán đơn giản trên CÙNG ứng viên và CÙNG fitness với GA (ablation tầng dưới).

Mọi router ở đây dùng đúng `CandidateGenerator` (K ứng viên, né nghẽn có tải dự kiến) và
`FitnessEvaluator` của GA (cùng trọng số, cùng mô hình tải M/M/1, cùng phạt, cùng
`ga.reroute_penalty`). Chúng chỉ khác GA ở cách chọn ứng viên cho mỗi luồng:

- `Cand0Router`: mọi luồng lấy ứng viên 0 (đường DQ ngắn nhất).
- `RandomKRouter`: mỗi luồng chọn đều ngẫu nhiên một ứng viên; rng = default_rng([seed, round(t·1000)]).
- `GreedyKRouter`: xét luồng tuần tự theo `routing_baselines.greedy.order` (mặc định tốc độ giảm
  dần, hòa thì giữ thứ tự đầu vào). Mỗi luồng chọn ứng viên làm J tăng ít nhất, với J tính trên tải
  nền + các luồng đã gán trước nó. `local_search=True` (Greedy-K+LS): sau đó duyệt lại từng luồng
  (cùng thứ tự), đổi sang ứng viên làm J toàn cục giảm nhiều nhất nếu giảm hơn
  `routing_baselines.local_search.min_improvement`; lặp tới khi một vòng không đổi được gì hoặc đủ
  `max_passes` vòng ⇒ nghiệm tối ưu cục bộ theo phép đổi đường của một luồng (1-opt).

"J trên tập luồng đã gán" dùng chính `FitnessEvaluator.evaluate`: luồng chưa gán có tốc độ 0 (không
tạo tải, không tốn pin) và hệ số 0 trong tổng (không đóng góp mục tiêu hay phạt).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from core.types import Flow, NetworkView, Weights
from ga.local import ORDERS, flow_order, greedy_assign, local_search, local_search_params
from ga.scheduler import FitnessEvaluator
from routing.candidates import CandidateGenerator
from routing.ga_router import RouteMemory, reroute_penalty_of
from weights.base import fill_missing



class CandidateRouter:
    """Khung chung: sinh ứng viên, dựng fitness, gọi `select`, ghi `last_info` giống GARouter."""

    def __init__(self, cfg: dict, seed: int | None = None) -> None:
        self.cfg = cfg
        self.seed = int(cfg["seed"] if seed is None else seed)
        self.candidates = CandidateGenerator(cfg, seed=self.seed)
        self.memory = RouteMemory()
        self.last_info: dict[str, Any] = {}

    def select(self, ev: FitnessEvaluator, net: NetworkView) -> tuple[np.ndarray, dict]:
        """Trả về (chỉ số ứng viên mỗi luồng, thống kê thêm)."""
        raise NotImplementedError

    def route(self, net: NetworkView, flows: list[Flow],
              weights: Weights | None) -> dict[int, list[str]]:
        t0 = time.perf_counter()
        w = fill_missing(weights, self.cfg)
        routable: list[Flow] = []
        cands: list[list[list[str]]] = []
        for f, c in zip(flows, self.candidates.for_flows(net, flows)):
            if c:
                routable.append(f)
                cands.append(c)
        t_cand = time.perf_counter() - t0
        info: dict[str, Any] = {
            "n_flows": len(flows), "n_routed": len(routable), "candidates_time_s": t_cand,
            "generations": 0, "ga_time_s": 0.0, "timed_out": False, "best_fitness": None,
            "history": [], "mean_candidates": float(np.mean([len(c) for c in cands])) if cands else 0.0,
        }
        if not routable:
            info["runtime_s"] = time.perf_counter() - t0
            self.last_info = info
            return {}
        cur = self.memory.current_idx(routable, cands) if reroute_penalty_of(self.cfg) else None
        ev = FitnessEvaluator(net, routable, cands, w, self.cfg, current_idx=cur)
        t1 = time.perf_counter()
        genes, extra = self.select(ev, net)
        fit, det = ev.evaluate(genes[None, :], details=True)
        info.update(extra)
        info.update({"ga_time_s": time.perf_counter() - t1, "best_fitness": float(fit[0]),
                     "objective": float(det["objective"][0]), "penalty": float(det["penalty"][0]),
                     "runtime_s": time.perf_counter() - t0})
        self.last_info = info
        out = {f.id: cands[i][int(genes[i])] for i, f in enumerate(routable)}
        self.memory.update(out)
        return out


class Cand0Router(CandidateRouter):
    """Mọi luồng đi ứng viên 0 (đường DQ ngắn nhất của bộ sinh ứng viên)."""

    def select(self, ev: FitnessEvaluator, net: NetworkView) -> tuple[np.ndarray, dict]:
        return np.zeros(ev.n_flows, dtype=np.int64), {}


class RandomKRouter(CandidateRouter):
    """Mỗi luồng chọn đều ngẫu nhiên một trong các ứng viên của nó."""

    def select(self, ev: FitnessEvaluator, net: NetworkView) -> tuple[np.ndarray, dict]:
        rng = np.random.default_rng([self.seed, int(round(float(net.t) * 1000))])
        return np.floor(rng.random(ev.n_flows) * ev.n_cand).astype(np.int64), {}


class GreedyKRouter(CandidateRouter):
    """Tham lam theo J (+ tùy chọn tìm kiếm cục bộ 1-opt)."""

    def __init__(self, cfg: dict, seed: int | None = None, local_search: bool = False) -> None:
        super().__init__(cfg, seed)
        self.order_mode, self.max_passes, self.min_improvement = local_search_params(cfg)
        self.local_search = bool(local_search)

    def select(self, ev: FitnessEvaluator, net: NetworkView) -> tuple[np.ndarray, dict]:
        order = flow_order(ev, self.order_mode)
        genes = greedy_assign(ev, order)
        extra: dict[str, Any] = {"greedy_fitness": float(ev.evaluate(genes[None, :])[0])}
        if self.local_search:
            genes, passes, moves = local_search(ev, genes, order, self.max_passes, self.min_improvement)
            extra |= {"ls_passes": passes, "ls_moves": moves}
        return genes, extra


__all__ = ["CandidateRouter", "Cand0Router", "RandomKRouter", "GreedyKRouter", "greedy_assign",
           "local_search", "flow_order", "ORDERS"]
