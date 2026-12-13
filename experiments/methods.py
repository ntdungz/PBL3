"""Registry phương pháp: tên → factory(cfg, seed) trả về (router, policy).

Thêm một phương pháp = thêm một dòng vào `METHODS` (ví dụ các biến thể LLM sau này).

Chế độ hàng đợi ưu tiên: tên `<phương pháp>@<chế độ>`, ví dụ `GA-Fixed@Static-Prio`.
Chế độ = ghi đè config `queue.priority` (+ tùy chọn hook sửa luồng trước khi chạy, cho oracle).
Thêm chế độ = thêm một dòng vào `QUEUE_MODES`; `Map:<ds><bw><be>` (vd. `Map:021`) = 3 lớp với
bản đồ dịch vụ → lớp tùy ý (cho lưới Best-Static).

Ngoài các tên cố định còn có họ phương pháp động `GA-W:<tên>`: GA với một bộ trọng số cố định
lấy từ `cfg["experiment"]["weight_grid"][<tên>]` (dùng cho lưới trọng số của bước 4). Bộ trọng
số `null` nghĩa là `weights.default`.

Ablation tầng dưới (routing/simple_assign.py): Cand0, Random-K, Greedy-K, Greedy-K+LS dùng
cùng ứng viên + fitness + FixedWeights với GA, chỉ khác cách chọn; GA-gen0/gen1/gen200 = GA-Fixed với
số thế hệ (và quần thể) khác.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Callable

from core.critical import is_critical
from core.types import SERVICE_TYPES, EpochRecord, Flow, Router, ServiceRequest, WeightPolicy, Weights
from rag import KBRetriever
from routing.dijkstra import MinDelayDijkstra, MinHopDijkstra, QueueAwareDijkstra
from routing.ga_router import GARouter
from routing.simple_assign import Cand0Router, GreedyKRouter, RandomKRouter
from sim.config import deep_merge
from weights.base import check_weights, default_weights, fill_missing, normalize_weights
from weights.fixed import FixedWeights
from weights.knn_policy import KNNWeights
from weights.llm_policy import LLMWeights
from weights.rule_based import RuleBasedWeights
from weights.rule_cong import RuleCongWeights

Factory = Callable[[dict, int], tuple[Router, WeightPolicy | None]]
GRID_PREFIX = "GA-W:"


@dataclass
class ConstantWeights:
    """WeightPolicy trả cùng một bộ trọng số ở mọi chu kỳ (đã chuẩn hóa)."""
    cfg: dict
    weights: Weights | None
    name: str = "const"

    def decide(self, state: dict, requests: list[ServiceRequest],
               history: list[EpochRecord]) -> tuple[Weights, dict]:
        t0 = time.perf_counter()
        w = default_weights(self.cfg) if self.weights is None else fill_missing(self.weights, self.cfg)
        return normalize_weights(w, self.cfg), {
            "latency_ms": (time.perf_counter() - t0) * 1e3, "fallback": False,
            "reasoning": f"bộ trọng số cố định '{self.name}'", "retrieved_ids": [],
        }


def _ga(policy_cls: Callable[[dict], WeightPolicy]) -> Factory:
    return lambda cfg, seed: (GARouter(cfg, seed=seed), policy_cls(cfg))


def _ga_with(ga_over: dict) -> Factory:
    """GA-Fixed với tham số GA khác (cùng ứng viên vì CandidateGenerator chỉ phụ thuộc seed + candidates.*)."""
    return lambda cfg, seed: (GARouter(deep_merge(cfg, {"ga": ga_over}), seed=seed), FixedWeights(cfg))


def _fixed(router_cls: Callable[..., Router], **kw: Any) -> Factory:
    return lambda cfg, seed: (router_cls(cfg, seed=seed, **kw), FixedWeights(cfg))


METHODS: dict[str, Factory] = {
    "Min-hop": lambda cfg, seed: (MinHopDijkstra(cfg), None),
    "Min-delay": lambda cfg, seed: (MinDelayDijkstra(cfg), None),
    "DQ-Dijkstra": lambda cfg, seed: (QueueAwareDijkstra(cfg), None),
    "GA-Fixed": _ga(FixedWeights),
    "GA-Rule": _ga(RuleBasedWeights),
    "GA-Rule-Cong": _ga(RuleCongWeights),
    # --- ablation tầng dưới
    "Cand0": _fixed(Cand0Router),
    "Random-K": _fixed(RandomKRouter),
    "Greedy-K": _fixed(GreedyKRouter),
    "Greedy-K+LS": _fixed(GreedyKRouter, local_search=True),
    "GA-gen0": _ga_with({"generations": 0}),
    "GA-gen1": _ga_with({"generations": 1}),
    "GA-gen200": _ga_with({"generations": 200, "population": 100}),
    # --- GA lai (memetic): từng cải tiến riêng và cả ba
    "GA-Seed": _ga_with({"hybrid": {"seed_greedy": True}}),
    "GA-MutN": _ga_with({"hybrid": {"mutation": "1/N"}}),
    "GA-LS": _ga_with({"hybrid": {"local_search": True}}),
    "GA-Hybrid": _ga_with({"hybrid": {"seed_greedy": True, "mutation": "1/N", "local_search": True}}),
    # --- KNN & LLM + RAG (CORE-LEO)
    "GA-KNN": _ga(KNNWeights),
    "GA-LLM": lambda cfg, seed: (GARouter(cfg, seed=seed), LLMWeights(cfg, use_rag=False, use_reflection=False)),
    "GA-LLM-Refl": lambda cfg, seed: (GARouter(cfg, seed=seed), LLMWeights(cfg, use_rag=False, use_reflection=True)),
    "GA-LLM-RAG": lambda cfg, seed: (GARouter(cfg, seed=seed), LLMWeights(
        cfg, use_rag=True, use_reflection=True, retriever=KBRetriever.from_cfg(cfg))),
    "GA-Hybrid-KNN": lambda cfg, seed: (
        GARouter(deep_merge(cfg, {"ga": {"hybrid": {"seed_greedy": True, "mutation": "1/N", "local_search": True}}}), seed=seed),
        KNNWeights(cfg),
    ),
    "GA-Hybrid-LLM-RAG": lambda cfg, seed: (
        GARouter(deep_merge(cfg, {"ga": {"hybrid": {"seed_greedy": True, "mutation": "1/N", "local_search": True}}}), seed=seed),
        LLMWeights(cfg, use_rag=True, use_reflection=True, retriever=KBRetriever.from_cfg(cfg)),
    ),
}

GA_METHODS = frozenset(n for n in METHODS if n.startswith("GA-"))
CANDIDATE_METHODS = GA_METHODS | {"Cand0", "Random-K", "Greedy-K", "Greedy-K+LS"}   # tốn sinh ứng viên


# ---------------------------------------------------------------- chế độ hàng đợi ưu tiên
FlowHook = Callable[[list[Flow], dict], list[Flow]]


def _classes(ds: int, bw: int, be: int, n: int | None = None) -> dict:
    sc = {"delay_sensitive": ds, "bandwidth_sensitive": bw, "best_effort": be}
    return {"queue": {"priority": {"n_classes": n or (max(sc.values()) + 1), "service_class": sc}}}


def oracle_critical_hook(flows: list[Flow], cfg: dict) -> list[Flow]:
    """Oracle: luồng khẩn cấp thật (core.critical, experiment.critical_fraction) → request.priority = 0."""
    frac = float((cfg.get("experiment") or {}).get("critical_fraction") or 0.0)
    if frac <= 0:
        raise ValueError("Oracle-Crit cần experiment.critical_fraction > 0")
    return [replace(f, request=replace(f.request, priority=0)) if is_critical(f.id, frac) else f
            for f in flows]


@dataclass(frozen=True)
class QueueMode:
    overrides: dict
    flow_hook: FlowHook | None = None


QUEUE_MODES: dict[str, QueueMode] = {
    "FIFO": QueueMode(_classes(0, 0, 0, n=1)),
    "Static-Prio": QueueMode(_classes(0, 1, 2)),                       # baseline viết tay
    "Oracle-Crit": QueueMode(_classes(1, 2, 3, n=4), oracle_critical_hook),  # khẩn cấp = lớp 0
    "Wrong-Prio": QueueMode(_classes(2, 1, 0)),                        # chọn sai: be cao nhất
}
MAP_PREFIX = "Map:"


def split_method(name: str) -> tuple[str, str | None]:
    """"GA-Fixed@Static-Prio" → ("GA-Fixed", "Static-Prio"); không có @ → (name, None)."""
    base, sep, mode = name.partition("@")
    return base, (mode if sep else None)


def queue_mode(mode: str | None) -> QueueMode | None:
    if mode is None:
        return None
    if mode in QUEUE_MODES:
        return QUEUE_MODES[mode]
    if mode.startswith(MAP_PREFIX):
        d = mode[len(MAP_PREFIX):]
        if len(d) == len(SERVICE_TYPES) and d.isdigit():
            return QueueMode(_classes(*(int(x) for x in d), n=3))
    raise KeyError(f"chế độ hàng đợi không tồn tại: {mode!r}; có: {sorted(QUEUE_MODES)} hoặc {MAP_PREFIX}<ds><bw><be>")


def method_overrides(name: str) -> dict:
    """Ghi đè config do chế độ hàng đợi của phương pháp (rỗng nếu không có @)."""
    qm = queue_mode(split_method(name)[1])
    return qm.overrides if qm else {}


def flow_hook(name: str) -> FlowHook | None:
    qm = queue_mode(split_method(name)[1])
    return qm.flow_hook if qm else None


def is_ga(name: str) -> bool:
    """Phương pháp dùng fitness + WeightPolicy của GA: GA và các baseline ablation trên cùng fitness
    (Cand0, Random-K, Greedy-K, Greedy-K+LS). Dijkstra thì không (policy = None)."""
    base = split_method(name)[0]
    return base in CANDIDATE_METHODS or base.startswith(GRID_PREFIX)


def uses_candidates(name: str) -> bool:
    """Phương pháp có sinh K ứng viên (chi phí chạy ~ GA). Hiện trùng is_ga."""
    return is_ga(name)


def make_method(name: str, cfg: dict, seed: int) -> tuple[Router, WeightPolicy | None]:
    """Tạo (router, policy) cho phương pháp `name` (phần sau @ là chế độ hàng đợi, xử lý ở run.py)."""
    name = split_method(name)[0]
    if name in METHODS:
        return METHODS[name](cfg, seed)
    if name.startswith(GRID_PREFIX):
        key = name[len(GRID_PREFIX):]
        grid = (cfg.get("experiment") or {}).get("weight_grid") or {}
        if key not in grid:
            raise KeyError(f"không có bộ trọng số '{key}' trong experiment.weight_grid")
        w = grid[key]
        if w is not None:
            errs = check_weights(fill_missing(w, cfg))
            if errs:
                raise ValueError(f"bộ trọng số '{key}' không hợp lệ: {errs}")
        return GARouter(cfg, seed=seed), ConstantWeights(cfg, w, key)
    raise KeyError(f"phương pháp không tồn tại: {name!r}; có: {sorted(METHODS)} hoặc {GRID_PREFIX}<tên>")


def expand_methods(names: list[str], cfg_experiment: dict[str, Any] | None) -> list[str]:
    """`GA-W:*` → mọi bộ trong weight_grid (giữ thứ tự)."""
    out: list[str] = []
    grid = (cfg_experiment or {}).get("weight_grid") or {}
    for n in names:
        if n == GRID_PREFIX + "*":
            out += [GRID_PREFIX + k for k in grid]
        else:
            out.append(n)
    return out


__all__ = ["METHODS", "GA_METHODS", "CANDIDATE_METHODS", "uses_candidates", "GRID_PREFIX", "ConstantWeights", "make_method",
           "expand_methods", "is_ga", "QUEUE_MODES", "QueueMode", "split_method", "queue_mode",
           "method_overrides", "flow_hook", "oracle_critical_hook"]
