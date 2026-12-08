"""Hàng đợi mức luồng, năng lượng, kịch bản sự cố."""
from __future__ import annotations

import numpy as np
import pytest

from core.types import gs_node, sat_node
from sim.energy import EnergyModel
from sim.failures import FailureSchedule, parse_failures
from sim.queue_model import step_queues

L = 1000.0           # bit/gói
R = 1e6              # 1 Mbps ⇒ 1000 gói/s
DT = 1.0


def _run(q, paths, offered, cap=100.0, dist=None, n_e=3):
    rate = np.full(n_e, R)
    dist = np.zeros(n_e) if dist is None else dist
    return step_queues(q, cap, rate, dist, L, DT, [np.array(p) for p in paths],
                       np.array(offered, dtype=float), iterations=5)


# ---------------------------------------------------------------- hàng đợi

def test_no_loss_below_capacity() -> None:
    q = np.zeros(3)
    res = _run(q, [[0, 1]], [500.0])
    assert res.lost_pkts[0] == pytest.approx(0.0)
    assert res.delivered_pkts[0] == pytest.approx(500.0)
    assert np.all(q == 0.0)


def test_overflow_causes_loss_and_full_queue() -> None:
    q = np.zeros(3)
    res = _run(q, [[0]], [1500.0])                      # vào 1500, ra 1000, dư 500 > cap 100
    assert res.lost_pkts[0] == pytest.approx(400.0)
    assert q[0] == pytest.approx(100.0)
    assert res.edge_overflow_pkts[0] == pytest.approx(400.0)


def test_partial_fill_without_loss() -> None:
    q = np.zeros(3)
    res = _run(q, [[0]], [1050.0])
    assert res.lost_pkts[0] == pytest.approx(0.0)
    assert q[0] == pytest.approx(50.0)
    res = _run(q, [[0]], [0.0])                          # khe sau xả hết
    assert q[0] == pytest.approx(0.0)


def test_loss_shared_by_contribution() -> None:
    q = np.zeros(3)
    res = _run(q, [[0], [0]], [1200.0, 600.0])           # dư 800 − cap 100 = 700 rơi, tỉ lệ 2:1
    assert res.lost_pkts.sum() == pytest.approx(700.0)
    assert res.lost_pkts[0] / res.lost_pkts[1] == pytest.approx(2.0)


def test_upstream_loss_reduces_downstream_load() -> None:
    q = np.zeros(3)
    # luồng A: 0 → 1 (cạnh 0 quá tải); luồng B chỉ dùng cạnh 1.
    res = _run(q, [[0, 1], [1]], [2000.0, 500.0])
    # A mất 900 ở cạnh 0 ⇒ chỉ 1100 vào cạnh 1; cạnh 1 nhận 1100 + 500 = 1600 ⇒ rơi 500 chia 11:5
    assert res.lost_pkts[0] + res.delivered_pkts[0] == pytest.approx(2000.0)
    assert res.lost_pkts[1] + res.delivered_pkts[1] == pytest.approx(500.0)
    assert res.lost_pkts[0] == pytest.approx(900.0 + 500.0 * 1100 / 1600, rel=1e-6)
    assert res.lost_pkts[1] == pytest.approx(500.0 * 500 / 1600, rel=1e-6)
    assert q[1] == pytest.approx(100.0)


def test_mass_conservation_random() -> None:
    rng = np.random.default_rng(0)
    n_e = 20
    q = rng.uniform(0, 50, n_e)
    paths = [rng.choice(n_e, size=rng.integers(1, 6), replace=False) for _ in range(30)]
    offered = rng.uniform(0, 800, 30)
    res = step_queues(q, 100.0, np.full(n_e, R), np.zeros(n_e), L, DT, paths, offered, 3)
    np.testing.assert_allclose(res.delivered_pkts + res.lost_pkts, offered, rtol=1e-9)
    assert np.all(res.lost_pkts >= -1e-9) and np.all(q <= 100.0 + 1e-9) and np.all(q >= 0)


def test_delay_formula() -> None:
    q = np.array([100.0, 0.0, 0.0])
    dist = np.array([3e6, 1.5e6, 0.0])
    res = _run(q, [[0, 1]], [100.0], dist=dist)
    # cạnh 0: Q 100 → 0 (vào 100, ra 1000) ⇒ Q̄ = 50
    expected = (3e6 + 1.5e6) / 299792458.0 + 2 * L / R + L * 50.0 / R
    assert res.delay_s[0] == pytest.approx(expected)


def test_empty_step_drains() -> None:
    q = np.array([1500.0, 10.0, 0.0])
    res = step_queues(q, 2000.0, np.full(3, R), np.zeros(3), L, DT, [], np.zeros(0))
    assert len(res.delivered_pkts) == 0
    np.testing.assert_allclose(q, [500.0, 0.0, 0.0])


# ---------------------------------------------------------------- năng lượng

def _ecfg(**kw) -> dict:
    e = {"battery_capacity_j": 100.0, "initial_soc": 1.0, "safe_soc": 0.2,
         "tx_energy_j_per_mb": 2.0, "charge_j_per_slot": 5.0}
    e.update(kw)
    return {"energy": e}


def test_energy_deduct_charge_clamp() -> None:
    bat = np.array([100.0, 50.0, 10.0])
    em = EnergyModel(_ecfg(), bat)
    used = em.step(np.array([10.0, 0.0, 30.0]))
    np.testing.assert_allclose(used, [20.0, 0.0, 60.0])
    np.testing.assert_allclose(bat, [85.0, 55.0, 0.0])   # kẹp dưới 0
    em.step(np.zeros(3))
    em.step(np.zeros(3))
    np.testing.assert_allclose(bat, [95.0, 65.0, 10.0])
    for _ in range(10):
        em.step(np.zeros(3))
    assert bat.max() == pytest.approx(100.0)             # kẹp trên cap
    assert em.total_consumed_j == pytest.approx(80.0)


def test_energy_low_battery_count() -> None:
    bat = np.array([100.0, 19.0, 5.0, 20.0])
    em = EnergyModel(_ecfg(), bat)
    assert em.n_low_battery() == 2
    assert em.n_low_battery(np.array([True, True, False, True])) == 1


def test_dead_sat_not_charged() -> None:
    bat = np.array([50.0, 50.0])
    EnergyModel(_ecfg(), bat).step(np.zeros(2), alive=np.array([True, False]))
    np.testing.assert_allclose(bat, [55.0, 50.0])


# ---------------------------------------------------------------- sự cố

def test_failure_schedule_single_and_multi() -> None:
    fs = FailureSchedule({"failures": [
        {"t": 300, "type": "node", "id": 5},
        {"t": 360, "type": "node", "ids": [4, 10, "Tokyo"]},
        {"t": 100, "type": "link", "id": [1, 2], "until": 200},
        {"t": 150, "type": "link", "ids": [[3, 4], ["sat:7", "gs:Delhi"]]},
    ]})
    n, links = fs.state_at(0)
    assert not n and not links
    n, links = fs.state_at(120)
    assert links == {frozenset((sat_node(1), sat_node(2)))} and not n
    n, links = fs.state_at(250)
    assert frozenset((sat_node(1), sat_node(2))) not in links       # đã hồi phục
    assert frozenset((sat_node(7), gs_node("Delhi"))) in links
    n, _ = fs.state_at(300)
    assert n == {sat_node(5)}
    n, _ = fs.state_at(400)
    assert n == {sat_node(5), sat_node(4), sat_node(10), gs_node("Tokyo")}


def test_failure_bad_type() -> None:
    with pytest.raises(ValueError):
        parse_failures([{"t": 1, "type": "meteor", "id": 3}])
    with pytest.raises(ValueError):
        parse_failures([{"t": 1, "type": "link", "id": [1, 2, 3]}])
    assert not FailureSchedule({"failures": []})
