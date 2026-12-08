"""Test sinh đường ứng viên."""
from __future__ import annotations

import copy

from core.types import gs_node
from routing.base import is_valid_path, path_edges
from routing.candidates import CandidateGenerator
from routing.dijkstra import QueueAwareDijkstra
from tests.fake_net import build_fake_net, congest, load_cfg, make_flows

SRC, DST = gs_node("Hanoi"), gs_node("London")


def test_k_distinct_valid_paths() -> None:
    net = build_fake_net(gs_links=3)
    k = net.cfg["candidates"]["k"]
    gen = CandidateGenerator(net.cfg)
    for src, dst in [(SRC, DST), (gs_node("Tokyo"), gs_node("NewYork")), (gs_node("Sydney"), SRC)]:
        paths = gen.get(net, src, dst)
        assert len(paths) == k
        assert len({tuple(p) for p in paths}) == k
        assert all(is_valid_path(net.graph, p, src, dst) for p in paths)


def test_first_candidate_is_dq_path() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 1, pairs=[("Hanoi", "London")])
    dq = QueueAwareDijkstra(net.cfg).route(net, flows, None)[0]
    assert CandidateGenerator(net.cfg).get(net, SRC, DST)[0] == dq


def test_noise_step_adds_variants() -> None:
    cfg = load_cfg()
    cfg["candidates"].update(ksp_k=1, congestion_rounds=0, noise_std=0.3)
    net = build_fake_net(cfg, gs_links=3)
    gen = CandidateGenerator(cfg)
    paths = gen.get(net, SRC, DST)
    src = gen.last_sources[(SRC, DST)]
    assert src["ksp"] == 1 and src["noise"] >= 1
    assert sum(src.values()) == len(paths) == cfg["candidates"]["k"]
    assert len({tuple(p) for p in paths}) == len(paths)
    assert all(is_valid_path(net.graph, p, SRC, DST) for p in paths)


def test_ksp_fill_when_noise_insufficient() -> None:
    cfg = load_cfg()
    cfg["candidates"].update(ksp_k=1, congestion_rounds=0, noise_std=0.0)
    net = build_fake_net(cfg, gs_links=3)
    gen = CandidateGenerator(cfg)
    paths = gen.get(net, SRC, DST)
    assert len(paths) == cfg["candidates"]["k"]
    assert gen.last_sources[(SRC, DST)]["ksp_fill"] == cfg["candidates"]["k"] - 1


def test_congestion_step_finds_detour() -> None:
    cfg = load_cfg()
    cfg["candidates"].update(ksp_k=1, noise_std=0.0)
    net = build_fake_net(cfg, gs_links=3)
    first = CandidateGenerator(cfg).get(net, SRC, DST)[0]
    mid = [n for n in first if n.startswith("sat:")][1:-1]
    congest(net, mid, util=0.95)
    gen = CandidateGenerator(cfg)
    paths = gen.get(net, SRC, DST)
    assert gen.last_sources[(SRC, DST)]["congestion"] >= 1
    hot = {e for e in path_edges(first)[2:-2]}
    assert any(not hot & set(path_edges(p)) for p in paths[1:])


def test_demand_aware_congestion() -> None:
    """Không có nghẽn sẵn, nhưng lô luồng tự gây cổ chai: for_flows phải cho đường né."""
    cfg = load_cfg()
    cfg["candidates"].update(ksp_k=1, noise_std=0.0)
    net = build_fake_net(cfg, gs_links=3)
    flows = make_flows(net, 8, service="bandwidth_sensitive", pairs=[("Hanoi", "London")])
    gen = CandidateGenerator(cfg)
    gen.get(net, SRC, DST)
    assert gen.last_sources[(SRC, DST)]["congestion"] == 0    # chưa biết tải dự kiến
    gen2 = CandidateGenerator(cfg)
    gen2.for_flows(net, flows)
    assert gen2.last_sources[(SRC, DST)]["congestion"] >= 1


def test_cache_and_determinism() -> None:
    net = build_fake_net(gs_links=3)
    gen = CandidateGenerator(net.cfg)
    a = gen.get(net, SRC, DST)
    b = gen.get(net, SRC, DST)
    assert a is b and gen.stats == {"hits": 1, "misses": 1}
    net.t = 1.0                                               # khe mới → tính lại
    gen.get(net, SRC, DST)
    assert gen.stats["misses"] == 2
    other = build_fake_net(gs_links=3)
    other.t = 1.0
    assert CandidateGenerator(copy.deepcopy(net.cfg)).get(other, SRC, DST) == gen.get(net, SRC, DST)


def test_missing_endpoint_returns_empty() -> None:
    net = build_fake_net(gs_links=3)
    gen = CandidateGenerator(net.cfg)
    assert gen.get(net, gs_node("Atlantis"), DST) == []
    assert gen.get(net, SRC, SRC) == []
