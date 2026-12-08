"""Hàng đợi ưu tiên ở mức engine/metrics và các chế độ hàng đợi trong experiments."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core.critical import is_critical
from core.types import SERVICE_TYPES
from experiments.methods import (
    QUEUE_MODES, flow_hook, is_ga, method_overrides, oracle_critical_hook, queue_mode, split_method,
)
from experiments.run import RunSpec, build_config
from sim.config import deep_merge, load_config
from sim.engine import run_simulation
from sim.traffic import generate_flows
from tests.test_sim_engine import MinDelayRouter
from topology import load_topology

OVER = {"sim": {"duration_s": 120, "decision_epoch_s": 60}, "traffic": {"load_scale": 3.0}}


def _prio(n, ds=0, bw=0, be=0):
    return {"queue": {"priority": {"n_classes": n, "service_class": {
        "delay_sensitive": ds, "bandwidth_sensitive": bw, "best_effort": be}}}}


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(overrides=OVER)


@pytest.fixture(scope="module")
def topo(cfg):
    return load_topology(cfg)


@pytest.fixture(scope="module")
def flows(cfg, topo):
    return generate_flows(cfg, topo.gs_names, seed=3)


class MapPolicy:
    """Policy trả info["queue_priority"] cố định (thử đường policy → engine)."""

    def __init__(self, qp):
        self.qp = qp

    def decide(self, state, requests, history):
        return None, {"latency_ms": 0.0, "fallback": False, "reasoning": "", "retrieved_ids": [],
                      "queue_priority": self.qp}


def _run(cfg, topo, flows, policy=None):
    return run_simulation(cfg, MinDelayRouter(), policy, topo=topo, flows=flows, seed=3)


def test_default_config_is_fifo(cfg) -> None:
    pr = cfg["queue"]["priority"]
    assert pr["n_classes"] == 1 and set(pr["service_class"].values()) == {0}


def test_engine_fifo_bit_identical_when_one_class(cfg, topo, flows) -> None:
    """n_classes = 3 nhưng mọi dịch vụ lớp 0 ⇒ kết quả đúng từng bit với FIFO."""
    a = _run(cfg, topo, flows)
    b = _run(deep_merge(cfg, _prio(3)), topo, flows)
    assert a.summary["all"]["loss_rate"] > 0.005                  # có nghẽn thật
    for k in ("all", "per_service"):
        assert a.summary[k] == b.summary[k]
    for k in (k for k in a.slot_log if k != "route_time_s"):     # bỏ thời gian thực
        assert np.array_equal(np.asarray(a.slot_log[k], dtype=float),
                              np.asarray(b.slot_log[k], dtype=float), equal_nan=True), k
    assert "queue_priority" not in a.summary and "per_class" not in a.summary
    assert b.summary["per_class"]["0"]["n_flows"] == a.summary["all"]["n_flows"]


def test_static_priority_helps_delay_sensitive(cfg, topo, flows) -> None:
    a = _run(cfg, topo, flows)
    b = _run(deep_merge(cfg, _prio(3, 0, 1, 2)), topo, flows)
    ps_a, ps_b = a.summary["per_service"], b.summary["per_service"]
    assert ps_b["delay_sensitive"]["loss_rate"] < ps_a["delay_sensitive"]["loss_rate"]
    assert ps_b["best_effort"]["loss_rate"] > ps_a["best_effort"]["loss_rate"]
    pc = b.summary["per_class"]
    assert pc["0"]["loss_rate"] <= pc["1"]["loss_rate"] <= pc["2"]["loss_rate"]
    n_by_svc = {s: ps_b[s]["n_flows"] for s in SERVICE_TYPES}
    assert pc["0"]["n_flows"] == n_by_svc["delay_sensitive"]
    assert pc["2"]["n_flows"] == n_by_svc["best_effort"]


def test_policy_queue_priority_overrides_config(cfg, topo, flows) -> None:
    c = deep_merge(cfg, _prio(3, 0, 1, 2))
    res = _run(c, topo, flows, MapPolicy({"best_effort": 0, "delay_sensitive": 2,
                                          "bogus": 1, "bandwidth_sensitive": "x"}))
    log = res.summary["queue_priority"]["class_map_log"]
    assert len(log) == 2
    assert log[0]["map"] == {"delay_sensitive": 2, "bandwidth_sensitive": 1, "best_effort": 0}
    pc = res.summary["per_class"]
    assert pc["0"]["n_flows"] == res.summary["per_service"]["best_effort"]["n_flows"]


def test_policy_class_clipped(cfg, topo, flows) -> None:
    c = deep_merge(cfg, _prio(2))
    res = _run(c, topo, flows, MapPolicy({"best_effort": 9, "delay_sensitive": -3}))
    assert res.summary["queue_priority"]["class_map_log"][0]["map"] == {
        "delay_sensitive": 0, "bandwidth_sensitive": 0, "best_effort": 1}


def test_request_priority_beats_service_map(cfg, topo, flows) -> None:
    c = deep_merge(cfg, _prio(3, 0, 1, 2))
    marked = {f.id for f in flows if f.request.service == "best_effort"}
    fl = [replace(f, request=replace(f.request, priority=0)) if f.id in marked else f for f in flows]
    res = _run(c, topo, fl, MapPolicy({"best_effort": 2}))
    pc = res.summary["per_class"]
    assert "2" not in pc or pc["2"]["n_flows"] == 0
    assert pc["0"]["n_flows"] == (res.summary["per_service"]["delay_sensitive"]["n_flows"]
                                  + res.summary["per_service"]["best_effort"]["n_flows"])


# ---------------------------------------------------------------- experiments: chế độ hàng đợi

def test_split_and_modes() -> None:
    assert split_method("GA-Fixed@Static-Prio") == ("GA-Fixed", "Static-Prio")
    assert split_method("DQ-Dijkstra") == ("DQ-Dijkstra", None)
    assert is_ga("GA-Fixed@FIFO") and not is_ga("DQ-Dijkstra@FIFO")
    assert method_overrides("GA-Fixed") == {} and flow_hook("GA-Fixed") is None
    assert method_overrides("X@FIFO")["queue"]["priority"]["n_classes"] == 1
    sp = method_overrides("X@Static-Prio")["queue"]["priority"]
    assert sp == {"n_classes": 3, "service_class": {"delay_sensitive": 0, "bandwidth_sensitive": 1,
                                                    "best_effort": 2}}
    oc = QUEUE_MODES["Oracle-Crit"].overrides["queue"]["priority"]
    assert oc["n_classes"] == 4 and min(oc["service_class"].values()) == 1
    m = queue_mode("Map:021").overrides["queue"]["priority"]
    assert m["n_classes"] == 3 and m["service_class"]["bandwidth_sensitive"] == 2
    for bad in ("Map:01", "Map:a12", "Nope"):
        with pytest.raises(KeyError):
            queue_mode(bad)


def test_build_config_applies_queue_mode() -> None:
    cfg = build_config(RunSpec("DQ-Dijkstra@Wrong-Prio", 2.0, 1))
    assert cfg["queue"]["priority"]["service_class"]["best_effort"] == 0
    assert cfg["queue"]["capacity_packets"] == load_config()["queue"]["capacity_packets"]
    assert build_config(RunSpec("DQ-Dijkstra@FIFO", 2.0, 1))["queue"] == build_config(
        RunSpec("DQ-Dijkstra", 2.0, 1))["queue"]


def test_oracle_hook_marks_only_critical(cfg, flows) -> None:
    c = deep_merge(cfg, {"experiment": {"critical_fraction": 0.1}})
    out = oracle_critical_hook(flows, c)
    crit = [f for f in out if f.request.priority == 0]
    assert crit and all(is_critical(f.id, 0.1) for f in crit)
    assert all(f.request.priority is None for f in out if not is_critical(f.id, 0.1))
    assert [f.id for f in out] == [f.id for f in flows]
    assert all(f.request.priority is None for f in flows)        # không sửa danh sách gốc
    with pytest.raises(ValueError):
        oracle_critical_hook(flows, cfg)


def test_sweep_queue_modes_cross_product(tmp_path) -> None:
    from experiments.sweep import load_plan
    p = tmp_path / "x.yaml"
    p.write_text("name: t\nmethods: [DQ-Dijkstra, GA-Fixed]\nqueue_modes: [FIFO, Map:021]\n"
                 "loads: [1]\nseeds: [1, 2]\n", encoding="utf-8")
    _, specs = load_plan(p)
    assert sorted({s.method for s in specs}) == ["DQ-Dijkstra@FIFO", "DQ-Dijkstra@Map:021",
                                                 "GA-Fixed@FIFO", "GA-Fixed@Map:021"]
    assert len(specs) == 8
    assert "Map_021" in str(next(s for s in specs if s.method.endswith("Map:021")).out_path())
