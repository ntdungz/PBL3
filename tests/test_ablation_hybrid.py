"""Test GA lai (ga.hybrid): tắt hết = GA thuần trùng từng bit; gieo tham lam, đột biến 1/N, 1-opt."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from experiments.methods import make_method
from ga.local import flow_order, greedy_assign
from ga.scheduler import FitnessEvaluator, GAParams, run_ga
from routing.candidates import CandidateGenerator
from routing.ga_router import GARouter
from routing.simple_assign import GreedyKRouter
from tests.fake_net import build_fake_net, make_flows
from weights.base import default_weights


def _congested():
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 30, seed=0, service="bandwidth_sensitive",
                       pairs=[("Hanoi", "London"), ("Tokyo", "London"), ("Sydney", "NewYork")])
    return net, flows


def _cfg(net, **hy) -> dict:
    cfg = copy.deepcopy(net.cfg)
    cfg["ga"]["hybrid"] = hy
    return cfg


def test_hybrid_off_is_bit_identical() -> None:
    """Không có khóa hybrid, hybrid toàn tắt: cùng đường, cùng lịch sử ở mọi lời gọi."""
    net, flows = _congested()
    a = GARouter(net.cfg, seed=3)
    b = GARouter(_cfg(net, seed_greedy=False, mutation=None, local_search=False), seed=3)
    for t in (0.0, 60.0):
        net.t = t
        assert a.route(net, flows, None) == b.route(net, flows, None)
        assert a.last_info["history"] == b.last_info["history"]
        assert a.last_info["best_fitness"] == b.last_info["best_fitness"]


def test_seed_greedy_not_worse_than_greedy() -> None:
    net, flows = _congested()
    g = GreedyKRouter(net.cfg, seed=1)
    g.route(net, flows, None)
    r = GARouter(_cfg(net, seed_greedy=True), seed=1)
    r.route(net, flows, None)
    assert r.last_info["greedy_fitness"] == pytest.approx(g.last_info["best_fitness"])
    assert r.last_info["best_fitness"] <= g.last_info["best_fitness"] + 1e-9
    assert r.last_info["history"][0] <= g.last_info["best_fitness"] + 1e-9     # có mặt ngay từ thế hệ 0


def test_local_search_improves_ga_and_is_1opt() -> None:
    net, flows = _congested()
    r = GARouter(_cfg(net, local_search=True), seed=1)
    out = r.route(net, flows, None)
    li = r.last_info
    assert li["best_fitness"] <= li["ga_fitness"] + 1e-9 and li["ls_passes"] >= 1
    cands = r.candidates.for_flows(net, flows)
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    genes = np.array([c.index(out[f.id]) for f, c in zip(flows, cands)])
    j = ev.evaluate(genes[None, :])[0]
    assert j == pytest.approx(li["best_fitness"])
    for i in range(len(flows)):
        for k in range(int(ev.n_cand[i])):
            alt = genes.copy()
            alt[i] = k
            assert ev.evaluate(alt[None, :])[0] >= j - 1e-9


def test_mutation_inv_n() -> None:
    net, flows = _congested()
    assert GAParams.from_cfg(net.cfg).mutation_mode == "rate"
    p = GAParams.from_cfg(_cfg(net, mutation="1/N"))
    assert p.mutation_mode == "inv_n"
    cands = CandidateGenerator(net.cfg, seed=1).for_flows(net, flows)
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    a = run_ga(ev, np.random.default_rng(0), GAParams.from_cfg(net.cfg))
    b = run_ga(ev, np.random.default_rng(0), p)
    assert a.history[0] == b.history[0] and a.history != b.history     # cùng quần thể đầu, khác đột biến
    with pytest.raises(ValueError):
        GAParams.from_cfg(_cfg(net, mutation="0.3"))


def test_run_ga_init_individual_is_kept() -> None:
    net, flows = _congested()
    cands = CandidateGenerator(net.cfg, seed=1).for_flows(net, flows)
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    g = greedy_assign(ev, flow_order(ev, "rate_desc"))
    jg = ev.evaluate(g[None, :])[0]
    res = run_ga(ev, np.random.default_rng(5), GAParams.from_cfg(net.cfg), init=[g])
    assert res.history[0] <= jg + 1e-12 and res.best_fitness <= jg + 1e-12


def test_hybrid_methods_registered() -> None:
    net, _ = _congested()
    full = make_method("GA-Hybrid", net.cfg, 1)[0]
    assert (full.seed_greedy, full.local_search, full.params.mutation_mode) == (True, True, "inv_n")
    assert make_method("GA-Seed", net.cfg, 1)[0].seed_greedy and not make_method("GA-Seed", net.cfg, 1)[0].local_search
    assert make_method("GA-LS", net.cfg, 1)[0].local_search
    assert make_method("GA-MutN", net.cfg, 1)[0].params.mutation_mode == "inv_n"
    assert make_method("GA-Hybrid@Static-Prio", net.cfg, 1)[0].seed_greedy
