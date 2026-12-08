"""Test ba baseline Dijkstra (và tính hợp lệ của GARouter) trên mạng giả."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.types import NetworkView, gs_node, is_gs
from routing.base import hop_delay_s, is_valid_path, path_delay_s, path_edges
from routing.dijkstra import MinDelayDijkstra, MinHopDijkstra, QueueAwareDijkstra
from routing.ga_router import GARouter
from tests.fake_net import build_fake_net, congest, fail_nodes, make_flows

ROOT = Path(__file__).resolve().parents[1]
ROUTERS = [MinHopDijkstra, MinDelayDijkstra, QueueAwareDijkstra, GARouter]


@pytest.fixture
def net():
    return build_fake_net(gs_links=3)


def test_fake_net_satisfies_protocol(net) -> None:
    assert isinstance(net, NetworkView)
    for _, d in net.graph.nodes(data=True):
        assert {"kind", "battery_j", "battery_cap_j"} <= d.keys()
    for _, _, d in net.graph.edges(data=True):
        assert {"kind", "distance_m", "prop_delay_s", "rate_bps", "queue_pkts",
                "queue_cap_pkts", "background_load_bps"} <= d.keys()


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_paths_valid(net, router_cls) -> None:
    flows = make_flows(net, 30, seed=1)
    routes = router_cls(net.cfg).route(net, flows, None)
    assert set(routes) == {f.id for f in flows}
    for f in flows:
        p = routes[f.id]
        assert is_valid_path(net.graph, p, gs_node(f.request.src), gs_node(f.request.dst))
        assert not any(is_gs(n) for n in p[1:-1])


def test_min_hop_has_fewest_hops(net) -> None:
    flows = make_flows(net, 30, seed=2)
    hop = MinHopDijkstra(net.cfg).route(net, flows, None)
    for cls in ROUTERS[1:]:
        other = cls(net.cfg).route(net, flows, None)
        for fid, p in other.items():
            assert len(hop[fid]) <= len(p)


def test_min_delay_is_minimal_free_delay(net) -> None:
    flows = make_flows(net, 20, seed=3)
    L = net.cfg["links"]["packet_size_bits"]
    md = MinDelayDijkstra(net.cfg).route(net, flows, None)
    for cls in (MinHopDijkstra, QueueAwareDijkstra):
        for fid, p in cls(net.cfg).route(net, flows, None).items():
            assert path_delay_s(net.graph, md[fid], L, with_queue=False) <= \
                path_delay_s(net.graph, p, L, with_queue=False) + 1e-12


def test_dq_dijkstra_avoids_congestion(net) -> None:
    flows = make_flows(net, 1, seed=0, pairs=[("Hanoi", "London")])
    base = MinDelayDijkstra(net.cfg).route(net, flows, None)[0]
    hot = [n for n in base if not is_gs(n)][1:-1]          # giữ vệ tinh truy nhập, nghẽn đoạn giữa
    congest(net, hot, queue_pkts=net.cfg["queue"]["capacity_packets"])
    L = net.cfg["links"]["packet_size_bits"]
    md = MinDelayDijkstra(net.cfg).route(net, flows, None)[0]
    dq = QueueAwareDijkstra(net.cfg).route(net, flows, None)[0]
    assert md == base                                       # min-delay không thấy hàng đợi
    assert len(set(dq) & set(hot)) < len(set(md) & set(hot))
    assert path_delay_s(net.graph, dq, L) < path_delay_s(net.graph, md, L)
    # trọng số DQ đúng công thức d/c + L/R + L·Q/R
    u, v = path_edges(md)[1]
    d = net.graph.edges[u, v]
    assert hop_delay_s(d, L) == pytest.approx(d["prop_delay_s"] + L / d["rate_bps"]
                                              + L * d["queue_pkts"] / d["rate_bps"])


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_failed_nodes_not_used(net, router_cls) -> None:
    flows = make_flows(net, 20, seed=4)
    before = MinDelayDijkstra(net.cfg).route(net, flows, None)
    failed = sorted({n for p in before.values() for n in p[2:-2]})[:4]
    fail_nodes(net, failed)
    routes = router_cls(net.cfg).route(net, flows, None)
    for f in flows:
        if f.id in routes:
            p = routes[f.id]
            assert not set(p) & set(failed)
            assert is_valid_path(net.graph, p, gs_node(f.request.src), gs_node(f.request.dst))


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_unroutable_flows_dropped(net, router_cls) -> None:
    flows = make_flows(net, 3, seed=5, pairs=[("Hanoi", "London"), ("Atlantis", "London"),
                                              ("Tokyo", "Tokyo")])
    routes = router_cls(net.cfg).route(net, flows, None)
    assert set(routes) == {0}


def test_isolated_ground_station_dropped(net) -> None:
    flows = make_flows(net, 1, seed=6, pairs=[("Sydney", "London")])
    access = [v for v in net.graph.successors(gs_node("Sydney"))]
    fail_nodes(net, access)
    for cls in ROUTERS:
        assert cls(net.cfg).route(net, flows, None) == {}


def test_no_sim_imports() -> None:
    for pkg in ("routing", "ga", "weights"):
        for f in (ROOT / pkg).rglob("*.py"):
            tree = ast.parse(f.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                assert not any(n == "sim" or n.startswith("sim.") for n in names), f
