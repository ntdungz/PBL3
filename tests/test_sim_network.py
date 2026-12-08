"""Network: thỏa NetworkView, ISL +Grid, GSL theo góc ngẩng, độ trễ lan truyền, nút hỏng."""
from __future__ import annotations

import numpy as np
import pytest

from core.types import NetworkView, gs_node, is_gs, is_sat, sat_node
from sim.config import load_config
from sim.network import Network
from topology import load_topology
from topology.common import elevation_and_range, gs_up_vectors

SHORT = {"sim": {"duration_s": 120}}
NODE_ATTRS = ("kind", "battery_j", "battery_cap_j")
EDGE_ATTRS = ("kind", "distance_m", "prop_delay_s", "rate_bps", "queue_pkts", "queue_cap_pkts",
              "background_load_bps")


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(overrides=SHORT)


@pytest.fixture(scope="module")
def topo(cfg):
    return load_topology(cfg)


@pytest.fixture()
def net(topo, cfg) -> Network:
    return Network(topo, cfg)


def test_satisfies_networkview(net) -> None:
    assert isinstance(net, NetworkView)
    assert net.t == 0.0
    assert net.cfg["links"]["packet_size_bits"] > 0


def test_node_and_edge_attributes(net) -> None:
    g = net.graph
    for n, d in g.nodes(data=True):
        assert is_sat(n) or is_gs(n)
        for a in NODE_ATTRS:
            assert a in d
        if d["kind"] == "gs":
            assert d["battery_j"] == float("inf")
    for u, v, d in g.edges(data=True):
        for a in EDGE_ATTRS:
            assert a in d, a
        assert g.has_edge(v, u)                       # liên kết hai chiều = hai cạnh có hướng
        assert d["prop_delay_s"] == pytest.approx(d["distance_m"] / 299792458.0)
    assert sat_node(0) in g and gs_node("Tokyo") in g


def test_isl_count_plus_grid_without_range_limit(topo, cfg) -> None:
    c = load_config(overrides={**SHORT, "constellation": {"isl_max_range_km": None,
                                                          "isl_min_altitude_km": None}})
    net = Network(topo, c)
    for k in (0, 60, 119):
        net.set_slot(k)
        isl = [e for e in net.graph.edges(data=True) if e[2]["kind"] == "isl"]
        assert len(isl) == 2 * len(topo.isl_pairs) == 2 * 2 * topo.num_sats


def test_isl_range_limit(net, cfg) -> None:
    rng = cfg["constellation"]["isl_max_range_km"]
    for k in (0, 50, 119):
        net.set_slot(k)
        isl = [d for *_, d in net.graph.edges(data=True) if d["kind"] == "isl"]
        assert 0 < len(isl) <= 2 * len(net.topo.isl_pairs)
        assert max(d["distance_m"] for d in isl) <= max(rng.values()) * 1000.0


def test_gsl_only_above_min_elevation(net, topo, cfg) -> None:
    min_el = cfg["constellation"]["min_elevation_deg"]
    up = gs_up_vectors(topo.gs_latlon_deg)
    for k in (0, 33, 119):
        net.set_slot(k)
        elev, _ = elevation_and_range(topo.gs_pos_m, up, topo.sat_pos_m[k])
        for g, city in enumerate(topo.gs_names):
            for n in range(topo.num_sats):
                has = net.graph.has_edge(gs_node(city), sat_node(n))
                assert has == (elev[g, n] >= min_el)
                assert has == net.graph.has_edge(sat_node(n), gs_node(city))
    assert any(d["kind"] == "gsl" for *_, d in net.graph.edges(data=True))


def test_gsl_changes_over_time(net) -> None:
    def gsl_set():
        return {(u, v) for u, v, d in net.graph.edges(data=True) if d["kind"] == "gsl"}
    net.set_slot(0)
    a = gsl_set()
    net.set_slot(119)
    assert gsl_set() != a


def test_propagation_delay_plausible(net, cfg) -> None:
    alt_m = cfg["constellation"]["altitude_km"] * 1000.0
    for u, v, d in net.graph.edges(data=True):
        if d["kind"] == "isl":
            assert 500e3 < d["distance_m"] < 5000e3
            assert 1.5e-3 < d["prop_delay_s"] < 17e-3              # vài nghìn km ⇒ cỡ ms
        else:
            assert alt_m * 0.99 < d["distance_m"] < 3500e3
            assert d["prop_delay_s"] >= alt_m / 299792458.0 * 0.99
    intra = [d for u, v, d in net.graph.edges(data=True)
             if d["kind"] == "isl" and net.graph.nodes[u]["plane"] == net.graph.nodes[v]["plane"]]
    assert all(13e-3 < d["prop_delay_s"] < 14e-3 for d in intra)   # ~4037 km cùng mặt phẳng


def test_failed_node_disappears(net) -> None:
    victim = sat_node(5)
    assert victim in net.graph
    net.set_failures({victim}, set())
    net.refresh()
    assert victim not in net.graph
    assert not any(victim in (net.edge_src[e], net.edge_dst[e]) for e in net.active_eids())
    net.set_slot(10)
    assert victim not in net.graph
    net.set_failures(set(), set())
    net.set_slot(11)
    assert victim in net.graph and net.graph.degree(victim) > 0


def test_failed_link_disappears(net) -> None:
    net.set_slot(0)
    u, v = next((u, v) for u, v, d in net.graph.edges(data=True) if d["kind"] == "isl")
    net.set_failures(set(), {frozenset((u, v))})
    net.refresh()
    assert not net.graph.has_edge(u, v) and not net.graph.has_edge(v, u)
    assert u in net.graph and v in net.graph


def test_queue_dropped_when_edge_removed(net) -> None:
    net.set_slot(0)
    eid = next(int(e) for e in net.active_eids() if not net.edge_is_isl[e])
    net.queue_pkts[eid] = 42.0
    u = net.edge_src[eid]
    net.set_failures({u}, set())
    net.refresh()
    assert net.queue_pkts[eid] == 0.0
    assert net.dropped_on_removal_pkts >= 42.0


def test_path_to_eids(net) -> None:
    net.set_slot(0)
    u, v = next(iter(net.graph.edges()))
    eids = net.path_to_eids([u, v])
    assert eids is not None and net.graph[u][v]["eid"] == eids[0]
    assert net.path_to_eids([u]) is None
    assert net.path_to_eids([gs_node("Tokyo"), gs_node("Delhi")]) is None


def test_sync_attrs_writes_queue_and_battery(net) -> None:
    eid = int(net.active_eids()[0])
    net.queue_pkts[eid] = 7.0
    net.battery_j[0] = 123.0
    net.sync_attrs()
    assert net.graph[net.edge_src[eid]][net.edge_dst[eid]]["queue_pkts"] == 7.0
    assert net.graph.nodes[sat_node(0)]["battery_j"] == 123.0


def test_rates_from_config(net, cfg) -> None:
    for *_, d in net.graph.edges(data=True):
        key = "isl_rate_mbps" if d["kind"] == "isl" else "gsl_rate_mbps"
        assert d["rate_bps"] == pytest.approx(cfg["links"][key] * 1e6)
        assert d["queue_cap_pkts"] == cfg["queue"]["capacity_packets"]
    assert np.all(net.queue_pkts == 0)
