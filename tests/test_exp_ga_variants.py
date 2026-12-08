"""Test công tắc ga.congestion_mode : max_util (mặc định cũ) và excess."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from ga.scheduler import FitnessEvaluator
from routing.candidates import CandidateGenerator
from tests.fake_net import build_fake_net, congest, load_cfg, make_flows, sats_near
from weights.base import default_weights


def _ev(mode: str | None, util: float | None = None, n: int = 10):
    cfg = load_cfg()
    if mode is not None:
        cfg["ga"]["congestion_mode"] = mode
    net = build_fake_net(cfg, gs_links=3)
    if util is not None:
        congest(net, sats_near(net, next(iter(net.graph.successors("gs:Hanoi"))), 2), util=util)
    flows = make_flows(net, n, seed=3)
    cands = CandidateGenerator(net.cfg).for_flows(net, flows)
    return FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg), len(flows)


def test_default_mode_is_max_util() -> None:
    ev_def, n = _ev(None, util=0.9)
    ev_max, _ = _ev("max_util", util=0.9)
    pop = np.zeros((1, n), dtype=int)
    assert ev_def.cong_mode == "max_util"
    assert np.allclose(ev_def.evaluate(pop), ev_max.evaluate(pop))


def test_excess_zero_when_idle_positive_when_hot() -> None:
    ev_idle, n = _ev("excess")
    _, d = ev_idle.evaluate(np.zeros((1, n), dtype=int), details=True)
    assert np.allclose(d["C"], 0.0)                 # mạng rảnh: mọi chặng dưới ngưỡng
    ev_hot, n = _ev("excess", util=0.95)
    _, d2 = ev_hot.evaluate(np.zeros((1, n), dtype=int), details=True)
    ev_max, _ = _ev("max_util", util=0.95)
    _, d3 = ev_max.evaluate(np.zeros((1, n), dtype=int), details=True)
    assert d2["C"].max() > 0
    assert np.all(d2["C"] >= 0)
    # luồng không đi qua chặng nào vượt ngưỡng thì C = 0 dù max_util > 0
    assert np.all((d2["C"] == 0) | (d3["C"] > ev_hot.cong_thr - 1e-9))


def test_invalid_mode_raises() -> None:
    with pytest.raises(ValueError):
        _ev("không_có")


# ---------------------------------------------------------------- oracle ưu tiên (ga.priority)
from ga.scheduler import is_critical, priority_weights  # noqa: E402
from experiments.run import critical_summary  # noqa: E402


def test_is_critical_fraction_and_determinism() -> None:
    ids = range(20000)
    frac = np.mean([is_critical(i, 0.1) for i in ids])
    assert 0.09 < frac < 0.11
    assert [is_critical(i, 0.1) for i in range(50)] == [is_critical(i, 0.1) for i in range(50)]
    assert not any(is_critical(i, 0.0) for i in range(100))


def test_priority_weights_default_and_configured() -> None:
    cfg = load_cfg()
    net = build_fake_net(cfg, gs_links=3)
    flows = make_flows(net, 200, seed=1)
    assert np.allclose(priority_weights(flows, cfg), 1.0)
    cfg["ga"]["priority"] = {"service": {"delay_sensitive": 5.0}, "critical_fraction": 0.1,
                             "critical_multiplier": 10.0}
    p = priority_weights(flows, cfg)
    for f, v in zip(flows, p):
        exp = (5.0 if f.request.service == "delay_sensitive" else 1.0) * (10.0 if is_critical(f.id, 0.1) else 1.0)
        assert v == pytest.approx(exp)


def test_priority_changes_fitness_only_when_enabled() -> None:
    ev0, n = _ev(None, util=0.95)
    pop = np.zeros((1, n), dtype=int)
    f0 = ev0.evaluate(pop)
    cfg = load_cfg()
    cfg["ga"]["priority"] = {"service": {s: 2.0 for s in ("delay_sensitive", "bandwidth_sensitive", "best_effort")}}
    net = build_fake_net(cfg, gs_links=3)
    congest(net, sats_near(net, next(iter(net.graph.successors("gs:Hanoi"))), 2), util=0.95)
    flows = make_flows(net, n, seed=3)
    cands = CandidateGenerator(net.cfg).for_flows(net, flows)
    ev2 = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    assert ev2.evaluate(pop)[0] == pytest.approx(2 * f0[0])


def test_critical_summary() -> None:
    cfg = load_cfg()
    rows = [{"id": i, "service": "delay_sensitive", "offered_mb": 10.0, "delivered_mb": 9.0,
             "loss_rate": 0.1, "delay_ms": 50.0 if i % 2 else 150.0} for i in range(400)]
    assert critical_summary(rows, cfg) is None
    cfg["experiment"] = {"critical_fraction": 0.1}
    cs = critical_summary(rows, cfg)
    assert cs["critical"]["n_flows"] + cs["others"]["n_flows"] == 400
    assert cs["critical"]["loss_rate"] == pytest.approx(0.1)
    assert 0 < cs["critical"]["qos_violation_rate"] < 1
