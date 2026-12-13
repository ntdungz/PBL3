"""Chưng cất kho kinh nghiệm RAG ngoại tuyến (Offline EKB) theo CORE-LEO.

Chạy mô phỏng trên tập seed huấn luyện (mặc định 101..103, tách biệt hoàn toàn tập test 1..5),
thử các bộ trọng số ứng viên và lưu cặp (state -> best_weights, metrics) vào `data/kb/core_leo_kb.jsonl`.

    .venv/bin/python -m experiments.build_kb --scenario configs/experiments/core_leo.yaml
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from core.types import Weights
from experiments.methods import ConstantWeights
from routing.ga_router import GARouter
from sim.config import ROOT, deep_merge, load_config
from sim.engine import run_simulation
from sim.traffic import generate_flows
from topology import load_topology

WEIGHT_CANDIDATES: dict[str, Weights | None] = {
    "default": None,
    "delay90": {
        "delay_sensitive": {"delay": 0.9, "congestion": 0.05, "energy": 0.05},
        "bandwidth_sensitive": {"delay": 0.9, "congestion": 0.05, "energy": 0.05},
        "best_effort": {"delay": 0.9, "congestion": 0.05, "energy": 0.05},
    },
    "cong90": {
        "delay_sensitive": {"delay": 0.05, "congestion": 0.9, "energy": 0.05},
        "bandwidth_sensitive": {"delay": 0.05, "congestion": 0.9, "energy": 0.05},
        "best_effort": {"delay": 0.05, "congestion": 0.9, "energy": 0.05},
    },
    "energy90": {
        "delay_sensitive": {"delay": 0.05, "congestion": 0.05, "energy": 0.9},
        "bandwidth_sensitive": {"delay": 0.05, "congestion": 0.05, "energy": 0.9},
        "best_effort": {"delay": 0.05, "congestion": 0.05, "energy": 0.9},
    },
    "cong_energy": {
        "delay_sensitive": {"delay": 0.1, "congestion": 0.45, "energy": 0.45},
        "bandwidth_sensitive": {"delay": 0.1, "congestion": 0.45, "energy": 0.45},
        "best_effort": {"delay": 0.1, "congestion": 0.45, "energy": 0.45},
    },
    "svc_strict": {
        "delay_sensitive": {"delay": 0.9, "congestion": 0.05, "energy": 0.05},
        "bandwidth_sensitive": {"delay": 0.05, "congestion": 0.9, "energy": 0.05},
        "best_effort": {"delay": 0.05, "congestion": 0.05, "energy": 0.9},
    },
    "svc_energy_protect": {
        "delay_sensitive": {"delay": 0.4, "congestion": 0.2, "energy": 0.4},
        "bandwidth_sensitive": {"delay": 0.1, "congestion": 0.3, "energy": 0.6},
        "best_effort": {"delay": 0.1, "congestion": 0.1, "energy": 0.8},
    },
}


SCENARIO_OVERRIDES: dict[str, dict] = {
    "eclipse_east": {},
    "eclipse_west": {
        "traffic": {
            "hotspots": [
                {"city": "New-York-Newark", "weight": 4, "t_start": 60, "t_end": 480},
                {"city": "London", "weight": 4, "t_start": 60, "t_end": 480},
            ]
        }
    },
    "eclipse_failure": {
        "failures": [
            {"t": 120, "type": "node", "id": 5},
            {"t": 200, "type": "node", "ids": [8, 13, 18, 26, 31, 34, 39, 47, 60]},
        ]
    },
    "eclipse_low_bat": {
        "energy": {"initial_soc": 0.45},
    },
}


def describe_state(state: dict, best_name: str, score: float, scenario: str = "eclipse_east") -> str:
    return (
        f"[{scenario}] load_ratio={state.get('load_ratio', 0):.2f}, "
        f"congested_links={state.get('n_congested_links', 0)}, "
        f"low_battery_sats={state.get('n_low_battery_sats', 0)}, "
        f"failed_nodes={state.get('n_failed_nodes', 0)}, "
        f"best_policy={best_name} (score={score:.3f})"
    )


def _epoch_score(rec: dict) -> float:
    ms = (rec.get("metrics") or {}).values()
    n_tot = sum(m.get("n_flows", 0) for m in ms)
    if n_tot <= 0:
        return 0.0
    loss = sum(m["loss_rate"] * m["n_flows"] for m in ms) / n_tot
    qos = sum(m["qos_violation_rate"] * m["n_flows"] for m in ms) / n_tot
    return float(loss + qos)


def _run_one(task: tuple) -> tuple[str, float, int, str, list, dict]:
    sc_name, sc_cfg, load, seed, name, w, topo = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = deep_merge(sc_cfg, {"seed": int(seed), "traffic": {"load_scale": float(load)}})
    flows = generate_flows(cfg, topo.gs_names, seed=int(seed))
    pol = ConstantWeights(cfg, w, name)
    res = run_simulation(cfg, GARouter(cfg, seed=int(seed)), pol, topo=topo, flows=flows, seed=int(seed))
    return sc_name, float(load), int(seed), name, res.history, res.summary["all"]


def build_kb_entries(
    base_cfg: dict,
    loads: list[float],
    seeds: list[int],
    *,
    scenarios: dict[str, dict] | None = None,
    candidates: dict[str, Weights | None] = WEIGHT_CANDIDATES,
    workers: int = 1,
) -> list[dict]:
    topo = load_topology(base_cfg)
    sc_map = scenarios if scenarios is not None else {"eclipse_east": {}}
    sc_cfgs = {sc: deep_merge(base_cfg, ov) for sc, ov in sc_map.items()}
    tasks = [
        (sc, sc_cfgs[sc], float(load), int(seed), name, w, topo)
        for sc in sc_cfgs
        for load in loads
        for seed in seeds
        for name, w in candidates.items()
    ]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            results = list(ex.map(_run_one, tasks))
    else:
        results = [_run_one(t) for t in tasks]

    grouped: dict[tuple[str, float, int], dict[str, tuple[list, dict]]] = {}
    for sc, load, seed, name, hist, summ in results:
        grouped.setdefault((sc, load, seed), {})[name] = (hist, summ)

    entries: list[dict] = []
    idx = 0
    for sc in sc_cfgs:
        for load in loads:
            for seed in seeds:
                runs = grouped[(sc, float(load), int(seed))]
                n_epochs = min(len(h) for h, _ in runs.values())
                for ep in range(n_epochs):
                    best_name = min(runs, key=lambda n: _epoch_score(runs[n][0][ep]))
                    hist, summ = runs[best_name]
                    rec = hist[ep]
                    sc_val = _epoch_score(rec)
                    idx += 1
                    entries.append({
                        "id": f"kb-{idx:04d}",
                        "description": describe_state(rec["state"], best_name, sc_val, sc),
                        "state": rec["state"],
                        "best_weights": rec["weights"],
                        "metrics": {
                            "epoch_score": round(sc_val, 4),
                            "loss_rate": round(summ["loss_rate"], 4),
                            "qos_violation_rate": round(summ["qos_violation_rate"], 4),
                        },
                        "meta": {"scenario": sc, "load": float(load), "seed": int(seed),
                                 "epoch": ep, "policy": best_name},
                    })
    return entries


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default=str(ROOT / "configs" / "experiments" / "core_leo.yaml"))
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIO_OVERRIDES),
                    choices=list(SCENARIO_OVERRIDES))
    ap.add_argument("--loads", type=float, nargs="+", default=[1.0, 2.0, 3.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--duration", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "data" / "kb" / "core_leo_kb.jsonl"))
    a = ap.parse_args(argv)

    cfg = deep_merge(load_config(a.scenario), {"sim": {"duration_s": int(a.duration)}})
    sc_map = {k: SCENARIO_OVERRIDES[k] for k in a.scenarios}
    entries = build_kb_entries(cfg, a.loads, a.seeds, scenarios=sc_map, workers=a.workers)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    print(f"Đã ghi {len(entries)} bản ghi vào {out}")


if __name__ == "__main__":
    main()
