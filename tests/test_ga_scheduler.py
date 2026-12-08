"""Test GA: hội tụ, chia tải, phản ứng với trọng số, tái lập, giới hạn thời gian."""
from __future__ import annotations

import numpy as np
import pytest

from core.types import SERVICE_TYPES, gs_node
from ga.scheduler import FitnessEvaluator, GAParams, run_ga
from routing.base import path_delay_s
from routing.candidates import CandidateGenerator
from routing.dijkstra import MinDelayDijkstra
from routing.ga_router import GARouter
from routing.load_model import evaluate_routes
from tests.fake_net import build_fake_net, congest, load_cfg, make_flows, set_battery
from weights.base import default_weights


def uniform_weights(delay: float, congestion: float, energy: float) -> dict:
    return {s: {"delay": delay, "congestion": congestion, "energy": energy} for s in SERVICE_TYPES}


def test_best_fitness_never_increases() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 60, seed=7)
    cands = CandidateGenerator(net.cfg).for_flows(net, flows)
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    res = run_ga(ev, np.random.default_rng(0))
    h = np.array(res.history)
    assert len(h) == res.generations + 1
    assert np.all(np.diff(h) <= 1e-12)
    assert ev.evaluate(res.best[None, :])[0] == pytest.approx(res.best_fitness)


def test_vectorized_matches_single_evaluation() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 25, seed=8)
    cands = CandidateGenerator(net.cfg).for_flows(net, flows)
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    rng = np.random.default_rng(1)
    pop = np.floor(rng.random((10, len(flows))) * ev.n_cand).astype(int)
    batch = ev.evaluate(pop)
    single = np.array([ev.evaluate(pop[i:i + 1])[0] for i in range(len(pop))])
    assert np.allclose(batch, single)


def test_flow_interaction_in_fitness() -> None:
    """Hai luồng chung một cạnh phải tạo tải cộng dồn (ρ tăng) so với một luồng."""
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 2, service="bandwidth_sensitive", pairs=[("Hanoi", "London")])
    cands = CandidateGenerator(net.cfg).for_flows(net, flows)
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    _, d2 = ev.evaluate(np.array([[0, 0]]), details=True)
    ev1 = FitnessEvaluator(net, flows[:1], cands[:1], default_weights(net.cfg), net.cfg)
    _, d1 = ev1.evaluate(np.array([[0]]), details=True)
    assert d2["C"][0, 0] == pytest.approx(2 * d1["C"][0, 0])


def test_ga_balances_bottleneck_better_than_min_delay() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 8, seed=0, service="bandwidth_sensitive",
                       pairs=[("Hanoi", "London"), ("Tokyo", "London")])
    md = evaluate_routes(net, flows, MinDelayDijkstra(net.cfg).route(net, flows, None))
    ga = evaluate_routes(net, flows, GARouter(net.cfg).route(net, flows, None))
    assert md.max_util > 1.0
    assert ga.max_util < md.max_util
    assert ga.n_overflow_edges < md.n_overflow_edges


def _weights_scenario():
    cfg = load_cfg()
    cfg["ga"]["horizon_s"] = 1.0           # tách riêng đánh đổi trễ / nghẽn khỏi phạt pin
    net = build_fake_net(cfg, gs_links=3)
    flows = make_flows(net, 6, seed=3, service="delay_sensitive", pairs=[("Hanoi", "London")])
    p = MinDelayDijkstra(cfg).route(net, flows, None)[0]
    mid = [n for n in p if n.startswith("sat:")][1:-1]
    congest(net, mid, util=0.7)            # nghẽn vừa: chưa tràn, nhưng mức sử dụng cao
    return net, flows


def test_weights_steer_route_choice() -> None:
    net, flows = _weights_scenario()
    L = net.cfg["links"]["packet_size_bits"]
    res = {}
    for name, w in {"delay": uniform_weights(0.9, 0.05, 0.05),
                    "cong": uniform_weights(0.05, 0.9, 0.05)}.items():
        routes = GARouter(net.cfg).route(net, flows, w)
        ev = evaluate_routes(net, flows, routes)
        free = np.mean([path_delay_s(net.graph, p, L, with_queue=False) for p in routes.values()])
        res[name] = (ev.max_util, free)
    assert res["cong"][0] < res["delay"][0]      # tăng congestion → né nghẽn
    assert res["delay"][1] < res["cong"][1]      # tăng delay → đường ngắn hơn


def test_energy_weight_avoids_low_battery() -> None:
    cfg = load_cfg()
    cfg["ga"]["horizon_s"] = 1.0
    net = build_fake_net(cfg, gs_links=3)
    flows = make_flows(net, 4, seed=3, service="best_effort", pairs=[("Hanoi", "London")])
    p = MinDelayDijkstra(cfg).route(net, flows, None)[0]
    low = [n for n in p if n.startswith("sat:")][1:-1]
    set_battery(net, low, 0.25)            # trên safe_soc, nên không bị phạt, chỉ đắt năng lượng
    used = {}
    for name, w in {"delay": uniform_weights(0.9, 0.05, 0.05),
                    "energy": uniform_weights(0.05, 0.05, 0.9)}.items():
        routes = GARouter(cfg).route(net, flows, w)
        used[name] = sum(len(set(r) & set(low)) for r in routes.values())
    assert used["energy"] < used["delay"]


def test_low_battery_penalty() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 2, seed=3, service="best_effort", pairs=[("Hanoi", "London")])
    cands = CandidateGenerator(net.cfg).for_flows(net, flows)
    sats0 = [n for n in cands[0][0] if n.startswith("sat:")][1:-1]
    set_battery(net, sats0, 0.1)           # dưới safe_soc
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    _, d = ev.evaluate(np.array([[0, 0]]), details=True)
    assert d["n_low_battery"][0, 0] >= len(sats0)


def test_qos_penalty_applied() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 1, service="delay_sensitive", pairs=[("Hanoi", "London")])
    flows[0].request.max_delay_ms = 1.0    # không thể đạt
    cands = CandidateGenerator(net.cfg).for_flows(net, flows)
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    _, d = ev.evaluate(np.array([[0]]), details=True)
    assert d["pen_qos"][0, 0] > 1.0


def test_same_seed_same_result() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 50, seed=9)
    a = GARouter(net.cfg).route(net, flows, None)
    b = GARouter(net.cfg).route(net, flows, None)
    assert a == b
    r = GARouter(net.cfg)
    r.route(net, flows, None)              # gọi lần hai trên cùng router cũng như vậy
    assert r.route(net, flows, None) == a


def test_none_weights_means_default() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 30, seed=10)
    assert GARouter(net.cfg).route(net, flows, None) == \
        GARouter(net.cfg).route(net, flows, default_weights(net.cfg))


def test_time_limit_returns_best_so_far() -> None:
    cfg = load_cfg()
    cfg["ga"].update(time_limit_s=0.0, generations=1000)
    net = build_fake_net(cfg, gs_links=3)
    flows = make_flows(net, 40, seed=11)
    r = GARouter(cfg)
    routes = r.route(net, flows, None)
    assert r.last_info["timed_out"] and r.last_info["generations"] < 1000
    assert set(routes) == {f.id for f in flows}
    for k in ("runtime_s", "generations", "ga_time_s", "candidates_time_s", "best_fitness"):
        assert k in r.last_info


def test_one_point_crossover_runs() -> None:
    cfg = load_cfg()
    cfg["ga"]["crossover"] = "one_point"
    net = build_fake_net(cfg, gs_links=3)
    flows = make_flows(net, 20, seed=12)
    r = GARouter(cfg)
    assert len(r.route(net, flows, None)) == 20
    assert np.all(np.diff(r.last_info["history"]) <= 1e-12)


def test_bad_crossover_rejected() -> None:
    cfg = load_cfg()
    cfg["ga"]["crossover"] = "two_point"
    with pytest.raises(ValueError):
        GAParams.from_cfg(cfg)


def test_empty_flows() -> None:
    net = build_fake_net(gs_links=3)
    r = GARouter(net.cfg)
    assert r.route(net, [], None) == {}
    assert r.last_info["n_routed"] == 0


def test_routes_start_end_at_gs() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 10, seed=13)
    for f in flows:
        p = GARouter(net.cfg).route(net, [f], None)[f.id]
        assert p[0] == gs_node(f.request.src) and p[-1] == gs_node(f.request.dst)
