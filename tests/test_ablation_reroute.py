"""Test chi phí đổi đường (ga.reroute_penalty), bộ đếm đổi đường của engine và thống kê ghi vào JSON."""
from __future__ import annotations

import copy

import networkx as nx
import numpy as np
import pytest

from core.types import gs_node, is_gs
from experiments.run import RunSpec, reroute_stats, run_one
from ga.scheduler import FitnessEvaluator
from routing.candidates import CandidateGenerator
from routing.ga_router import GARouter
from routing.simple_assign import GreedyKRouter
from sim.config import load_config
from sim.engine import run_simulation
from sim.traffic import generate_flows
from tests.fake_net import build_fake_net, make_flows
from topology import load_topology
from weights.base import default_weights

SHORT = {"sim": {"duration_s": 180, "decision_epoch_s": 60}}   # cùng thời lượng với test engine (cache topo)


def _net_flows(n: int = 40, seed: int = 4):
    net = build_fake_net(gs_links=3)
    return net, make_flows(net, n, seed=seed)


def test_reroute_penalty_zero_bit_identical() -> None:
    """Không có khóa, khóa = 0: cùng đường, cùng lịch sử fitness (từng bit) ở mọi lời gọi."""
    net, flows = _net_flows()
    cfg_none = copy.deepcopy(net.cfg)
    cfg_none["ga"].pop("reroute_penalty", None)
    cfg_zero = copy.deepcopy(net.cfg)
    cfg_zero["ga"]["reroute_penalty"] = 0.0
    a, b = GARouter(cfg_none, seed=3), GARouter(cfg_zero, seed=3)
    for t in (0.0, 60.0):
        net.t = t
        assert a.route(net, flows, None) == b.route(net, flows, None)
        assert a.last_info["history"] == b.last_info["history"]


def test_reroute_penalty_adds_exact_cost() -> None:
    net, flows = _net_flows(20)
    cands = CandidateGenerator(net.cfg, seed=1).for_flows(net, flows)
    w = default_weights(net.cfg)
    cur = np.zeros(len(flows), dtype=np.int64)
    cur[::4] = -1                                      # luồng không có đường hiện tại: không bị phạt
    cfg = copy.deepcopy(net.cfg)
    cfg["ga"]["reroute_penalty"] = 0.7
    ev0 = FitnessEvaluator(net, flows, cands, w, net.cfg, current_idx=cur)     # hệ số 0 ⇒ bỏ qua current_idx
    ev1 = FitnessEvaluator(net, flows, cands, w, cfg, current_idx=cur)
    pop = np.floor(np.random.default_rng(0).random((8, len(flows))) * ev0.n_cand).astype(np.int64)
    moved = ((cur >= 0)[None, :] & (pop != cur[None, :])).sum(axis=1)
    assert np.allclose(ev1.evaluate(pop) - ev0.evaluate(pop), 0.7 * moved)
    assert ev0.current_idx is None


@pytest.mark.parametrize("router_cls", [GARouter, GreedyKRouter])
def test_large_reroute_penalty_keeps_current_paths(router_cls) -> None:
    net, flows = _net_flows(40)
    cfg = copy.deepcopy(net.cfg)
    cfg["ga"]["reroute_penalty"] = 1000.0
    r = router_cls(cfg, seed=2)
    first = r.route(net, flows, None)
    net.t = 60.0                                        # khe khác: ứng viên nhiễu và seed GA đổi
    second = r.route(net, flows, None)
    cands = r.candidates.for_flows(net, flows)
    still = [f.id for f, c in zip(flows, cands) if first[f.id] in c]
    assert still and all(second[i] == first[i] for i in still)


def test_ga_without_penalty_reroutes_some_flows() -> None:
    """Đối chứng cho test trên: không phạt thì GA (seed theo t) đổi đường một phần luồng."""
    net, flows = _net_flows(40)
    r = GARouter(net.cfg, seed=2)
    first = r.route(net, flows, None)
    net.t = 60.0
    second = r.route(net, flows, None)
    assert sum(first[i] != second[i] for i in first) > 0


class ShortestRouter:
    """Đường ngắn nhất theo prop_delay; tự nhớ đường đã trả để tính số lần đổi đường kỳ vọng."""

    def __init__(self) -> None:
        self.prev: dict[int, list[str] | None] = {}
        self.expected = 0

    def route(self, net, flows, weights):
        out = {}
        for f in flows:
            src = gs_node(f.request.src)
            w = lambda u, v, d, src=src: None if (is_gs(u) and u != src) else d["prop_delay_s"]
            try:
                out[f.id] = nx.shortest_path(net.graph, src, gs_node(f.request.dst), weight=w)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass
            old = self.prev.get(f.id)
            new = out.get(f.id)
            if old is not None:
                self.expected += new != old
            self.prev[f.id] = new
        return out


def test_engine_counts_path_changes() -> None:
    cfg = load_config(overrides=SHORT)
    topo = load_topology(cfg)
    flows = generate_flows(cfg, topo.gs_names, seed=5)
    r = ShortestRouter()
    res = run_simulation(cfg, r, None, topo=topo, flows=flows)
    assert sum(c["n_changed"] for c in res.route_calls) == r.expected
    assert sum(res.slot_log["n_path_changed"]) == r.expected
    ep = [c for c in res.route_calls if c["kind"] == "epoch" and c["n_prev_routed"]]
    assert ep and all(0 <= c["n_changed"] <= c["n_prev_routed"] for c in ep)
    st = reroute_stats(res.route_calls)
    assert st["epoch_n_prev"] == sum(c["n_prev_routed"] for c in ep)
    assert 0.0 <= st["epoch_change_frac"] <= 1.0


def test_run_json_records_calls_and_reroute() -> None:
    d = run_one(RunSpec("Greedy-K", 0.5, 1, "base", "t_c3", SHORT | {"ga": {"time_limit_s": None}}), save=False)
    calls = d["ga"]["calls"]
    n = d["ga"]["n_calls"]
    assert len(calls["generations"]) == n == len(calls["runtime_s"]) == len(calls["best_fitness"])
    assert d["ga"]["epoch_mean_fitness"] is not None
    assert 0.0 <= d["reroute"]["epoch_change_frac"] <= 1.0
    assert "n_path_changed" in d["slot_log"]
