"""Engine, summarize_state, metrics. Router tối giản viết ngay trong file này (không dùng routing/)."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from core.types import (
    SERVICE_TYPES, WEIGHT_KEYS, Flow, NetworkView, ServiceRequest, Weights, gs_node, is_gs,
)
from sim.config import load_config
from sim.engine import SLOT_LOG_KEYS, Engine, run_simulation
from sim.metrics import MetricsCollector
from sim.network import Network
from sim.state import STATE_KEYS, summarize_state
from sim.traffic import generate_flows
from topology import load_topology

DUR = 180
OVER = {"sim": {"duration_s": DUR, "decision_epoch_s": 60}}


class MinDelayRouter:
    """Đường ngắn nhất theo prop_delay_s (networkx). Ghi lại mọi lời gọi để kiểm tra."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def route(self, net: NetworkView, flows: list[Flow], weights: Weights | None) -> dict[int, list[str]]:
        bg = sum(d["background_load_bps"] for *_, d in net.graph.edges(data=True))
        self.calls.append({"t": net.t, "ids": [f.id for f in flows], "weights": weights, "bg": bg})
        out = {}
        for f in flows:
            src = gs_node(f.request.src)
            w = lambda u, v, d, src=src: None if (is_gs(u) and u != src) else d["prop_delay_s"]
            try:
                out[f.id] = nx.shortest_path(net.graph, src, gs_node(f.request.dst), weight=w)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass
        return out


class NoRouteRouter:
    def route(self, net, flows, weights):
        return {}


class BadRouter:
    """Trả về đường không hợp lệ (nhảy thẳng gs → gs)."""

    def route(self, net, flows, weights):
        return {f.id: [gs_node(f.request.src), gs_node(f.request.dst)] for f in flows}


class RecordingPolicy:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def decide(self, state, requests, history):
        self.calls.append((state, list(requests), len(history)))
        w = {s: {k: 1.0 / len(WEIGHT_KEYS) for k in WEIGHT_KEYS} for s in SERVICE_TYPES}
        return w, {"latency_ms": 0.0, "fallback": False, "reasoning": "test", "retrieved_ids": []}


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(overrides=OVER)


@pytest.fixture(scope="module")
def topo(cfg):
    return load_topology(cfg)


@pytest.fixture(scope="module")
def flows(cfg, topo):
    return generate_flows(cfg, topo.gs_names, seed=42)


# ---------------------------------------------------------------- engine

def test_engine_runs_with_router_and_policy(cfg, topo, flows) -> None:
    router, policy = MinDelayRouter(), RecordingPolicy()
    res = run_simulation(cfg, router, policy, topo=topo, flows=flows)
    assert len(res.history) == DUR // 60
    assert len(policy.calls) == DUR // 60
    assert [c[2] for c in policy.calls] == [0, 1, 2]                 # history tăng dần
    for rec in res.history:
        assert set(rec) == {"t", "state", "weights", "metrics", "info"}
        assert set(rec["state"]) == set(STATE_KEYS)
        assert set(rec["metrics"]) == set(SERVICE_TYPES)
        for m in rec["metrics"].values():
            assert set(m) == {"n_flows", "delay_ms", "per_hop_delay_ms", "loss_rate",
                              "throughput_mbps", "qos_violation_rate"}
        assert rec["weights"] is not None and rec["info"]["reasoning"] == "test"
    assert [r["t"] for r in res.history] == [60.0, 120.0, 180.0]
    # trọng số được truyền tới router
    assert all(c["weights"] is not None for c in router.calls)
    for key in SLOT_LOG_KEYS:
        assert len(res.slot_log[key]) == DUR
    s = res.summary
    assert s["timing"]["decide_calls"] == 3 and s["timing"]["route_calls"] == len(router.calls)
    assert s["invalid_paths"] == 0


def test_epoch_reroutes_all_and_incremental_only_new_or_broken(cfg, topo, flows) -> None:
    router = MinDelayRouter()
    res = run_simulation(cfg, router, None, topo=topo, flows=flows)
    epoch_calls = [c for c in router.calls if c["t"] % 60 == 0]
    assert epoch_calls and all(c["bg"] == 0.0 for c in epoch_calls)  # mọi luồng trong lời gọi
    inc = [c for c in router.calls if c["t"] % 60 != 0]
    # luồng mới trong lời gọi giữa chu kỳ là luồng có start_t trong khe đó
    for c in inc:
        for fid in c["ids"]:
            f = flows[fid]
            assert f.start_t < c["t"] + 1.0
    # có lời gọi giữa chu kỳ thấy tải nền > 0
    assert any(c["bg"] > 0 for c in inc)
    assert all(rc["kind"] in ("epoch", "incremental") for rc in res.route_calls)


def test_background_load_matches_other_flows(cfg, topo, flows) -> None:
    eng = Engine(cfg, MinDelayRouter(), None, topo=topo, flows=flows)
    seen = []

    class Check:
        def route(self, net, fl, w):
            ids = {f.id for f in fl}
            expect = sum(len(s.eids) * s.rate_bps for s in eng_active() if s.flow.id not in ids
                         and s.eids is not None)
            got = sum(d["background_load_bps"] for *_, d in net.graph.edges(data=True))
            seen.append((expect, got))
            return MinDelayRouter().route(net, fl, w)

    actives: list = []
    orig_route = eng._route

    def spy(states, others, kind, t):
        actives[:] = others + states
        return orig_route(states, others, kind, t)

    def eng_active():
        return actives

    eng._route = spy
    eng.router = Check()
    eng.run()
    assert len(seen) > 10
    for expect, got in seen:
        assert got == pytest.approx(expect, rel=1e-9, abs=1e-6)


def test_deterministic(cfg, topo) -> None:
    a = run_simulation(cfg, MinDelayRouter(), None, topo=topo,
                       flows=generate_flows(cfg, topo.gs_names, 9)).summary["all"]
    b = run_simulation(cfg, MinDelayRouter(), None, topo=topo,
                       flows=generate_flows(cfg, topo.gs_names, 9)).summary["all"]
    assert a == b


def test_physical_plausibility_and_load_trend(topo) -> None:
    out = {}
    for ls in (0.5, 3.0):
        c = load_config(overrides={**OVER, "traffic": {"load_scale": ls}})
        out[ls] = run_simulation(c, MinDelayRouter(), None, topo=topo,
                                 flows=generate_flows(c, topo.gs_names, 1)).summary["all"]
    for s in out.values():
        assert 20.0 < s["delay_ms"] < 300.0
        assert 2.0 < s["avg_hops"] < 15.0
        assert 0.0 <= s["loss_rate"] <= 1.0
    assert out[3.0]["loss_rate"] > out[0.5]["loss_rate"]
    assert out[3.0]["loss_rate_queue"] > out[0.5]["loss_rate_queue"]


def test_no_route_counts_as_loss(cfg, topo, flows) -> None:
    for router in (NoRouteRouter(), BadRouter()):
        s = run_simulation(cfg, router, None, topo=topo, flows=flows).summary
        assert s["all"]["loss_rate"] == pytest.approx(1.0)
        assert s["all"]["throughput_mbps"] == 0.0
    assert run_simulation(cfg, BadRouter(), None, topo=topo, flows=flows).summary["invalid_paths"] > 0


class GsTransitRouter:
    """Đi nguồn → vệ tinh → TRẠM KHÁC → vệ tinh → đích (quá cảnh qua gs) nếu có thể."""

    def route(self, net, flows, weights):
        g = net.graph
        out = {}
        for f in flows:
            src, dst = gs_node(f.request.src), gs_node(f.request.dst)
            if src not in g or dst not in g:
                continue
            for s1 in g.successors(src):
                relay = next((n for n in g.successors(s1) if is_gs(n) and n not in (src, dst)), None)
                if relay is None:
                    continue
                try:
                    tail = nx.shortest_path(g, relay, dst, weight="prop_delay_s")
                except nx.NetworkXNoPath:
                    continue
                out[f.id] = [src, s1] + tail
                break
        return out


def test_gs_transit_rejected_by_default(cfg, topo, flows) -> None:
    s = run_simulation(cfg, GsTransitRouter(), None, topo=topo, flows=flows).summary
    assert s["invalid_paths"] > 0 and s["all"]["loss_rate"] == pytest.approx(1.0)
    c = load_config(overrides={**OVER, "sim": {**OVER["sim"], "allow_gs_transit": True}})
    s2 = run_simulation(c, GsTransitRouter(), None, topo=topo, flows=flows).summary
    assert s2["all"]["loss_rate"] < 0.5


def test_failure_triggers_reroute(topo) -> None:
    # hỏng nhiều vệ tinh giữa chu kỳ ⇒ đường bị đứt phải được định tuyến lại ngay
    c = load_config(overrides={**OVER, "failures": [{"t": 30, "type": "node", "ids": list(range(0, 66, 3))}]})
    fl = generate_flows(c, topo.gs_names, 4)
    router = MinDelayRouter()
    res = run_simulation(c, router, None, topo=topo, flows=fl)
    assert res.slot_log["n_failed_nodes"][29] == 0 and res.slot_log["n_failed_nodes"][30] == 22
    assert res.slot_log["n_rerouted"][30] > 0
    assert any(rc["t"] == 30.0 and rc["kind"] == "incremental" for rc in res.route_calls)
    assert res.history[0]["state"]["n_failed_nodes"] == 0
    assert res.history[1]["state"]["n_failed_nodes"] == 22


def test_energy_decreases_with_traffic(cfg, topo, flows) -> None:
    res = run_simulation(cfg, MinDelayRouter(), None, topo=topo, flows=flows)
    assert res.summary["energy"]["total_consumed_j"] > 0
    assert res.summary["all"]["energy_eff_mb_per_j"] > 0
    assert min(res.slot_log["min_soc"]) < 1.0


# ---------------------------------------------------------------- summarize_state

def test_summarize_state_keys_and_values(cfg, topo) -> None:
    net = Network(topo, cfg)
    st = summarize_state(net, 0.0)
    assert set(st) == set(STATE_KEYS)
    for k, v in st.items():
        if k == "service_mix":
            assert set(v) == set(SERVICE_TYPES)
        else:
            assert isinstance(v, (int, float)) and not isinstance(v, bool)
    # tạo hàng đợi giả: 3 vệ tinh có hàng đợi > ngưỡng nóng
    hot = cfg["queue"]["hot_queue_packets"]
    marked = set()
    for eid in net.active_eids():
        s = net.edge_src_sat[eid]
        if s >= 0 and s not in marked and len(marked) < 3:
            net.queue_pkts[eid] = net.queue_cap_pkts
            marked.add(s)
    st = summarize_state(net, 0.0)
    assert st["n_hot_sats"] == 3 and st["n_congested_links"] == 3
    assert st["queue_mean"] == pytest.approx(3 * net.queue_cap_pkts / topo.num_sats, abs=1e-3)
    assert hot < net.queue_cap_pkts
    net.battery_j[:5] = 0.0
    net.set_failures({"sat:1"}, set())
    net.refresh()
    st = summarize_state(net, 0.0)
    assert st["n_failed_nodes"] == 1 and st["n_low_battery_sats"] == 4


# ---------------------------------------------------------------- metrics

def _flow(i, svc, max_delay=None) -> Flow:
    return Flow(id=i, request=ServiceRequest("A", "B", svc, 1.0, max_delay), start_t=0.0, size_mb=10.0)


def test_metrics_aggregation(cfg) -> None:
    flows = [_flow(0, "delay_sensitive", 100.0), _flow(1, "bandwidth_sensitive"), _flow(2, "best_effort")]
    m = MetricsCollector(cfg, flows)
    ids = np.array([0, 1, 2])
    # khe 1: luồng 0 trễ 50 ms, luồng 1 mất 10%, luồng 2 không có đường
    m.record_slot(ids, np.array([100.0, 100.0, 100.0]), np.array([100.0, 90.0, 0.0]),
                  np.array([0.0, 10.0, 0.0]), np.array([0.0, 0.0, 100.0]),
                  np.array([0.05, 0.04, np.nan]), np.array([4, 5, 0]), np.array([1.0, 1.0, 0.0]))
    # khe 2: luồng 0 trễ 150 ms
    m.record_slot(ids[:1], np.array([100.0]), np.array([100.0]), np.zeros(1), np.zeros(1),
                  np.array([0.15]), np.array([4]), np.array([1.0]))
    s = m.summary(duration_s=2.0)
    ds = s["per_service"]["delay_sensitive"]
    assert ds["delay_ms"] == pytest.approx(100.0)
    assert ds["jitter_ms"] == pytest.approx(50.0)
    assert ds["per_hop_delay_ms"] == pytest.approx(25.0)
    assert ds["qos_violation_rate"] == 0.0                 # TB 100 ms không vượt 100 ms
    bw = s["per_service"]["bandwidth_sensitive"]
    assert bw["loss_rate"] == pytest.approx(0.1) and bw["qos_violation_rate"] == 1.0
    assert s["per_service"]["best_effort"]["loss_rate"] == 1.0
    assert s["per_service"]["best_effort"]["qos_violation_rate"] == 0.0   # không có ràng buộc
    a = s["all"]
    assert a["loss_rate"] == pytest.approx(110.0 / 400.0)
    pkt_mb = cfg["links"]["packet_size_bits"] / 1e6
    assert a["throughput_mbps"] == pytest.approx(290.0 * pkt_mb / 2.0)
    assert a["energy_eff_mb_per_j"] == pytest.approx(290.0 * pkt_mb / 3.0)
    ep = m.epoch_metrics(2.0)
    assert ep["delay_sensitive"]["delay_ms"] == pytest.approx(100.0)
    assert m.epoch_metrics(4.0)["delay_sensitive"]["n_flows"] == 0           # đã reset
