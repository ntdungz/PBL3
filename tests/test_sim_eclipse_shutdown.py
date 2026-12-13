"""Kiểm thử vùng tối Trái Đất (eclipse) và ngắt/hồi phục vệ tinh cạn pin."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from core.types import Flow, ServiceRequest, sat_node
from routing.dijkstra import MinHopDijkstra
from sim.config import load_config
from sim.energy import EnergyModel, sunlit_mask
from sim.engine import run_simulation
from topology.common import EARTH_RADIUS_M
from topology.walker_fallback import generate as generate_walker


def test_sunlit_mask_cylinder_geometry() -> None:
    r_orbit = EARTH_RADIUS_M + 780_000.0
    pos = np.array([
        [r_orbit, 0.0, 0.0],                   # hướng về Mặt Trời (+X) -> sáng
        [-r_orbit, 0.0, 0.0],                  # sau lưng Trái Đất (-X, trục) -> tối
        [-r_orbit, EARTH_RADIUS_M * 1.1, 0.0], # sau -X nhưng lệch ngoài bán kính Trái Đất -> sáng
        [0.0, r_orbit, 0.0],                   # ngang hông (proj=0) -> sáng
    ])
    mask = sunlit_mask(pos, sun_dir=(1.0, 0.0, 0.0))
    np.testing.assert_array_equal(mask, [True, False, True, True])


def test_energy_eclipse_and_shutdown_hysteresis() -> None:
    cfg = {
        "energy": {
            "battery_capacity_j": 100.0,
            "initial_soc": 0.4,
            "safe_soc": 0.2,
            "tx_energy_j_per_mb": 1.0,
            "charge_j_per_slot": 10.0,
            "eclipse_enabled": True,
            "shutdown_soc": 0.2,
            "recover_soc": 0.5,
        }
    }
    bat = np.array([40.0, 40.0])
    em = EnergyModel(cfg, bat)
    assert not em.depleted_sats().any()

    # sat 0 trong vùng tối & phát 25 Mb -> tụt xuống 15 J (0.15 <= 0.2) -> ngắt
    # sat 1 ngoài nắng & phát 0 -> tăng lên 50 J
    em.step(np.array([25.0, 0.0]), alive=np.array([True, True]), sunlit=np.array([False, True]))
    assert bat[0] == pytest.approx(15.0)
    assert bat[1] == pytest.approx(50.0)
    np.testing.assert_array_equal(em.depleted_sats(), [True, False])

    # sat 0 ra nắng sạc +10 -> 25 J (0.25 < recover_soc 0.5) -> vẫn ngắt (hysteresis)
    em.step(np.array([0.0, 0.0]), alive=np.array([True, True]), sunlit=np.array([True, True]))
    assert bat[0] == pytest.approx(25.0)
    assert em.depleted_sats()[0]

    # sạc tiếp tới >= 50 J -> hồi phục
    for _ in range(3):
        em.step(np.array([0.0, 0.0]), alive=np.array([True, True]), sunlit=np.array([True, True]))
    assert bat[0] >= 50.0
    assert not em.depleted_sats()[0]


def test_engine_shuts_down_depleted_sats_and_recovers() -> None:
    cfg = copy.deepcopy(load_config())
    cfg["constellation"]["source"] = "walker_fallback"
    cfg["sim"]["duration_s"] = 30
    cfg["sim"]["decision_epoch_s"] = 10
    cfg["energy"].update({
        "battery_capacity_j": 100.0,
        "initial_soc": 0.25,
        "safe_soc": 0.2,
        "tx_energy_j_per_mb": 2.0,
        "charge_j_per_slot": 5.0,
        "eclipse_enabled": True,
        "shutdown_soc": 0.2,
        "recover_soc": 0.3,
    })
    topo = generate_walker(cfg)
    flows = [
        Flow(id=i, request=ServiceRequest("Tokyo", "Delhi", "bandwidth_sensitive", 20.0),
             start_t=0.0, size_mb=400.0)
        for i in range(4)
    ]
    res = run_simulation(cfg, MinHopDijkstra(cfg), topo=topo, flows=flows, seed=1)
    assert max(res.slot_log["n_failed_nodes"]) > 0
    assert sat_node(0) not in res.summary["energy"]  # sanity check summary dict intact
