"""Bộ ghi trace cho trình xem 3D: không đổi kết quả mô phỏng, CZML hợp lệ và tham chiếu đúng thực thể."""
from __future__ import annotations

import copy
import json

import numpy as np

from core.types import Flow, ServiceRequest
from routing.dijkstra import MinDelayDijkstra
from sim.config import load_config
from sim.engine import run_simulation
from topology.walker_fallback import generate as generate_walker
from viz.czml import build_czml, build_meta, isl_level, runs, soc_level
from viz.trace import TraceRecorder


def _setup():
    cfg = copy.deepcopy(load_config())
    cfg["constellation"]["source"] = "walker_fallback"
    cfg["sim"]["duration_s"] = 20
    cfg["sim"]["decision_epoch_s"] = 10
    cfg["energy"].update({"battery_capacity_j": 1000.0, "initial_soc": 0.9, "safe_soc": 0.2,
                          "tx_energy_j_per_mb": 0.1, "charge_j_per_slot": 5.0, "eclipse_enabled": True,
                          "shutdown_soc": 0.2, "recover_soc": 0.3})
    cfg["traffic"]["hotspots"] = [{"city": "Tokyo", "weight": 4, "t_start": 0, "t_end": 20}]
    topo = generate_walker(cfg)
    flows = [Flow(id=i, request=ServiceRequest("Tokyo", dst, svc, rate),
                  start_t=float(i), size_mb=200.0)
             for i, (dst, svc, rate) in enumerate([("Delhi", "bandwidth_sensitive", 20.0),
                                                   ("London", "delay_sensitive", 2.0),
                                                   ("Paris", "best_effort", 5.0),
                                                   ("Delhi", "bandwidth_sensitive", 20.0)])]
    return cfg, topo, flows


def test_trace_does_not_change_results_and_builds_valid_czml() -> None:
    cfg, topo, flows = _setup()
    plain = run_simulation(cfg, MinDelayDijkstra(cfg), topo=topo, flows=flows, seed=1)
    tr = TraceRecorder(n_paths=3, focus_cities=["Tokyo"])
    traced = run_simulation(cfg, MinDelayDijkstra(cfg), topo=topo, flows=flows, seed=1, trace=tr)
    assert plain.summary["all"] == traced.summary["all"]
    for key, col in plain.slot_log.items():          # route_time_s là thời gian thực, bỏ qua
        if key != "route_time_s":
            np.testing.assert_array_equal(np.asarray(col, float), np.asarray(traced.slot_log[key], float))

    a = tr.arrays()
    n = len(plain.slot_log["t"])
    assert a["soc"].shape == (n, topo.num_sats)
    assert a["isl_util"].shape == (n, len(topo.isl_pairs))
    assert any(p is not None for slot in tr.paths for p in slot)
    # ô 0 ưu tiên băng thông, ô 1 nhạy trễ
    assert tr.paths[1][0][1] == "bandwidth_sensitive"
    assert tr.paths[1][1][1] == "delay_sensitive"

    doc = build_czml(topo, tr, cfg, title="test", pos_step=5)
    json.dumps(doc)
    assert doc[0]["id"] == "document"
    ids = {p["id"] for p in doc}
    assert {"eclipse", "sat0", "gs0"} <= ids
    for p in doc:                                    # mọi tham chiếu trỏ tới thực thể có thật
        pos = p.get("polyline", {}).get("positions")
        for part in (pos if isinstance(pos, list) else [pos] if pos else []):
            for r in part["references"]:
                assert r.split("#")[0] in ids
    meta = build_meta(tr, traced, cfg, {"method": "Min-delay"})
    assert len(meta["soc_pct"]) == n and len(meta["slots"]["n_eclipse"]) == n
    json.dumps(meta)


def test_levels_and_runs() -> None:
    assert runs([1, 1, 2, 2, 2, 1]) == [(0, 2, 1), (2, 5, 2), (5, 6, 1)]
    lv = soc_level(np.array([0.9, 0.5, 0.3, 0.1, 0.5, 0.5]), np.array([0, 0, 0, 0, 1, 2]), 0.25)
    assert lv.tolist() == [0, 1, 2, 3, 4, 5]
    il = isl_level(np.array([0.1, 0.5, 0.8, 1.2, 0.1, 0.1]), np.array([0, 0, 0, 0, 0.8, 0]),
                   np.array([True] * 5 + [False]))
    assert il.tolist() == [0, 1, 2, 3, 3, -1]
