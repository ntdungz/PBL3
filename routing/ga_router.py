"""GARouter: sinh K đường ứng viên cho mỗi luồng rồi chạy GA chọn đường.

GA không biết trọng số đến từ đâu (cố định, luật, KNN hay LLM): chỉ nhận `weights`.
`weights is None` → dùng cfg["weights"]["default"]; loại dịch vụ thiếu cũng lấy từ mặc định.

Chi phí đổi đường (ga.reroute_penalty, mặc định 0): router nhớ đường đã trả cho mỗi
luồng (`RouteMemory`) và báo cho fitness ứng viên nào trùng đường hiện tại.

GA lai (memetic, khóa ga.hybrid, mặc định tắt hết = GA thuần trùng từng bit):
    seed_greedy: true   gieo nghiệm tham lam (ga.local.greedy_assign) vào quần thể đầu
                        ⇒ nhờ elitism, J cuối ≤ J của Greedy-K
    mutation: "1/N"     xác suất đột biến mỗi gen = 1/số luồng (thay cho mutation_rate)
    local_search: true  sau GA chạy 1-opt (ga.local.local_search) trên cá thể tốt nhất
Thứ tự xét luồng và tham số 1-opt lấy từ routing_baselines.* (chung với Greedy-K+LS).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from core.types import Flow, NetworkView, Weights
from ga.local import flow_order, greedy_assign, local_search, local_search_params
from ga.scheduler import FitnessEvaluator, GAParams, run_ga
from routing.candidates import CandidateGenerator
from weights.base import fill_missing


class RouteMemory:
    """Đường router đã trả cho mỗi luồng ở các lời gọi trước (để tính chi phí đổi đường)."""

    def __init__(self) -> None:
        self.paths: dict[int, tuple[str, ...]] = {}

    def current_idx(self, flows: list[Flow], cands: list[list[list[str]]]) -> np.ndarray:
        """Chỉ số ứng viên trùng đường hiện tại của mỗi luồng, −1 nếu chưa có / không còn trong ứng viên."""
        out = np.full(len(flows), -1, dtype=np.int64)
        for i, (f, c) in enumerate(zip(flows, cands)):
            cur = self.paths.get(f.id)
            if cur is not None:
                for k, p in enumerate(c):
                    if tuple(p) == cur:
                        out[i] = k
                        break
        return out

    def update(self, routes: dict[int, list[str]]) -> None:
        self.paths.update({fid: tuple(p) for fid, p in routes.items()})


def hybrid_of(cfg: dict) -> tuple[bool, bool]:
    """(seed_greedy, local_search) của GA lai; mutation 1/N đọc trong GAParams.from_cfg."""
    h = cfg["ga"].get("hybrid") or {}
    return bool(h.get("seed_greedy", False)), bool(h.get("local_search", False))


def reroute_penalty_of(cfg: dict) -> float:
    return float(cfg["ga"].get("reroute_penalty", 0.0) or 0.0)


class GARouter:
    """Router dùng GA. `last_info` chứa thời gian chạy và số thế hệ của lần gọi gần nhất."""

    def __init__(self, cfg: dict, seed: int | None = None) -> None:
        self.cfg = cfg
        self.seed = int(cfg["seed"] if seed is None else seed)
        self.params = GAParams.from_cfg(cfg)
        self.candidates = CandidateGenerator(cfg, seed=self.seed)
        self.memory = RouteMemory()
        self.seed_greedy, self.local_search = hybrid_of(cfg)
        self.order_mode, self.ls_passes, self.ls_min_impr = local_search_params(cfg)
        self.last_info: dict[str, Any] = {}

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
            "n_flows": len(flows), "n_routed": len(routable),
            "candidates_time_s": t_cand, "generations": 0, "ga_time_s": 0.0,
            "timed_out": False, "best_fitness": None, "history": [],
            "mean_candidates": float(np.mean([len(c) for c in cands])) if cands else 0.0,
        }
        if not routable:
            info["runtime_s"] = time.perf_counter() - t0
            self.last_info = info
            return {}

        cur = self.memory.current_idx(routable, cands) if reroute_penalty_of(self.cfg) else None
        evaluator = FitnessEvaluator(net, routable, cands, w, self.cfg, current_idx=cur)
        # Giới hạn thời gian tính cho cả lời gọi: phần GA được hưởng phần còn lại.
        params = self.params
        if params.time_limit_s is not None:
            params = GAParams(**{**params.__dict__,
                                 "time_limit_s": max(params.time_limit_s - t_cand, 0.0)})
        rng = np.random.default_rng([self.seed, int(round(net.t * 1000))])
        init: list[np.ndarray] = []
        order = None
        if self.seed_greedy or self.local_search:
            order = flow_order(evaluator, self.order_mode)
        t_g = time.perf_counter()
        if self.seed_greedy:
            init.append(greedy_assign(evaluator, order))
            info["greedy_fitness"] = float(evaluator.evaluate(init[0][None, :])[0])
        t_greedy = time.perf_counter() - t_g
        res = run_ga(evaluator, rng, params, init=init or None)
        best, best_fit = res.best, res.best_fitness
        t_ls = 0.0
        if self.local_search:
            t_l = time.perf_counter()
            best, passes, moves = local_search(evaluator, best, order, self.ls_passes, self.ls_min_impr)
            best_fit = float(evaluator.evaluate(best[None, :])[0])
            t_ls = time.perf_counter() - t_l
            info.update({"ga_fitness": res.best_fitness, "ls_passes": passes, "ls_moves": moves})
        _, det = evaluator.evaluate(best[None, :], details=True)

        info.update({
            "generations": res.generations, "ga_time_s": res.runtime_s + t_greedy + t_ls,
            "timed_out": res.timed_out, "best_fitness": best_fit, "history": res.history,
            "objective": float(det["objective"][0]), "penalty": float(det["penalty"][0]),
            "runtime_s": time.perf_counter() - t0,
        })
        self.last_info = info
        out = {f.id: cands[i][int(best[i])] for i, f in enumerate(routable)}
        self.memory.update(out)
        return out


__all__ = ["GARouter", "RouteMemory", "reroute_penalty_of", "hybrid_of"]
