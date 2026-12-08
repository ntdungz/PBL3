"""Test baseline gán đơn giản (routing/simple_assign.py) và các phương pháp ablation."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from experiments.methods import METHODS, is_ga, make_method, uses_candidates
from ga.scheduler import FitnessEvaluator
from routing.candidates import CandidateGenerator
from routing.ga_router import GARouter
from routing.simple_assign import (
    Cand0Router, GreedyKRouter, RandomKRouter, flow_order, greedy_assign, local_search,
)
from tests.fake_net import build_fake_net, load_cfg, make_flows
from weights.base import default_weights


def _congested():
    """Nhiều luồng băng thông lớn dồn vào ít cặp trạm ⇒ đường ngắn nhất bị quá tải."""
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 30, seed=0, service="bandwidth_sensitive",
                       pairs=[("Hanoi", "London"), ("Tokyo", "London"), ("Sydney", "NewYork")])
    return net, flows


def _evaluator(net, flows):
    cands = CandidateGenerator(net.cfg, seed=1).for_flows(net, flows)
    return FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg), cands


def _fit(router, net, flows) -> float:
    router.route(net, flows, None)
    return router.last_info["best_fitness"]


def test_cand0_takes_first_candidate() -> None:
    net, flows = _congested()
    r = Cand0Router(net.cfg, seed=1)
    out = r.route(net, flows, None)
    cands = r.candidates.for_flows(net, flows)
    assert all(out[f.id] == c[0] for f, c in zip(flows, cands))


def test_random_k_valid_and_seeded() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 40, seed=3)
    r = RandomKRouter(net.cfg, seed=1)
    a = r.route(net, flows, None)
    cands = r.candidates.for_flows(net, flows)
    assert all(a[f.id] in c for f, c in zip(flows, cands))
    assert RandomKRouter(net.cfg, seed=1).route(net, flows, None) == a          # cùng (seed, t) ⇒ cùng kết quả
    ev, _ = _evaluator(net, flows)
    g = [np.floor(np.random.default_rng([1, t]).random(len(flows)) * ev.n_cand) for t in (0, 60000)]
    assert not np.array_equal(g[0], g[1])                                       # khác t ⇒ khác lựa chọn
    idx = [c.index(a[f.id]) for f, c in zip(flows, cands)]
    assert len(set(idx)) > 1                                                    # không phải toàn ứng viên 0


def test_greedy_not_worse_than_cand0_and_ls_not_worse_than_greedy() -> None:
    net, flows = _congested()
    j0 = _fit(Cand0Router(net.cfg, seed=1), net, flows)
    g = GreedyKRouter(net.cfg, seed=1)
    jg = _fit(g, net, flows)
    ls = GreedyKRouter(net.cfg, seed=1, local_search=True)
    jls = _fit(ls, net, flows)
    assert jg < j0                         # mạng nghẽn: tham lam chia tải tốt hơn đường ngắn nhất
    assert jls <= jg + 1e-9
    assert ls.last_info["greedy_fitness"] == pytest.approx(jg)
    assert ls.last_info["ls_passes"] >= 1


def test_greedy_never_worse_than_cand0_uncongested() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 20, seed=5)
    assert _fit(GreedyKRouter(net.cfg, seed=1), net, flows) <= _fit(Cand0Router(net.cfg, seed=1), net, flows) + 1e-9


def test_local_search_reaches_1opt() -> None:
    net, flows = _congested()
    ev, _ = _evaluator(net, flows)
    order = flow_order(ev, "rate_desc")
    genes, passes, _ = local_search(ev, greedy_assign(ev, order), order, 50, 1e-9)
    assert passes < 50
    j = ev.evaluate(genes[None, :])[0]
    for i in range(ev.n_flows):
        for k in range(int(ev.n_cand[i])):
            alt = genes.copy()
            alt[i] = k
            assert ev.evaluate(alt[None, :])[0] >= j - 1e-9


def test_greedy_first_flow_sees_only_itself() -> None:
    """Luồng đầu tiên được gán chọn ứng viên tốt nhất khi chỉ có mình nó (+ tải nền)."""
    net, flows = _congested()
    ev, cands = _evaluator(net, flows)
    order = flow_order(ev, "rate_desc")
    genes = greedy_assign(ev, order)
    i = int(order[0])
    solo = FitnessEvaluator(net, [flows[i]], [cands[i]], default_weights(net.cfg), net.cfg)
    k = int(ev.n_cand[i])
    assert genes[i] == int(np.argmin(solo.evaluate(np.arange(k)[:, None])))
    # trạng thái evaluator được khôi phục sau khi gán
    ev2, _ = _evaluator(net, flows)
    assert np.array_equal(ev.rate_flow, ev2.rate_flow) and np.array_equal(ev.prio, ev2.prio)


def test_flow_order_modes() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 12, seed=2)
    ev, _ = _evaluator(net, flows)
    d = flow_order(ev, "rate_desc")
    assert np.all(np.diff(ev.rate_flow[d]) <= 0)
    assert np.all(np.diff(ev.rate_flow[flow_order(ev, "rate_asc")]) >= 0)
    assert np.array_equal(flow_order(ev, "input"), np.arange(12))
    cfg = copy.deepcopy(load_cfg())
    cfg["routing_baselines"]["greedy"]["order"] = "bogus"
    with pytest.raises(ValueError):
        GreedyKRouter(cfg)


def test_ablation_methods_registered() -> None:
    cfg = load_cfg()
    names = ["Cand0", "Random-K", "Greedy-K", "Greedy-K+LS", "GA-gen0", "GA-gen1", "GA-gen200"]
    assert set(names) <= set(METHODS)
    for n in names:
        router, policy = make_method(n, cfg, 1)
        assert policy is not None and is_ga(n) and uses_candidates(n)
    assert make_method("GA-gen0", cfg, 1)[0].params.generations == 0
    r200 = make_method("GA-gen200", cfg, 1)[0]
    assert (r200.params.generations, r200.params.population) == (200, 100)
    assert make_method("Greedy-K+LS@Static-Prio", cfg, 1)[0].local_search
    assert not is_ga("DQ-Dijkstra") and not uses_candidates("DQ-Dijkstra")


def test_ga_gen0_is_best_of_initial_population() -> None:
    """GA-gen0 không tệ hơn Cand0 theo J (cá thể đầu = mọi luồng đi ứng viên 0)."""
    net, flows = _congested()
    cfg = copy.deepcopy(net.cfg)
    cfg["ga"]["generations"] = 0
    r = GARouter(cfg, seed=1)
    r.route(net, flows, None)
    assert r.last_info["generations"] == 0 and len(r.last_info["history"]) == 1
    assert r.last_info["best_fitness"] <= _fit(Cand0Router(net.cfg, seed=1), net, flows) + 1e-9
