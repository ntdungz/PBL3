"""Chưng cất kho kinh nghiệm RAG ngoại tuyến (Offline EKB) theo CORE-LEO.

Chạy mô phỏng trên tập seed huấn luyện (mặc định 101..103, tách biệt hoàn toàn tập test 1..5),
thử các bộ trọng số ứng viên và lưu cặp (state -> best_weights, metrics) vào `data/kb/core_leo_kb.jsonl`.

    .venv/bin/python -m experiments.build_kb --scenario configs/experiments/core_leo.yaml
"""
from __future__ import annotations

import argparse
import json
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


def describe_state(state: dict, best_name: str, score: float) -> str:
    return (
        f"load_ratio={state.get('load_ratio', 0):.2f}, "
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


def build_kb_entries(
    base_cfg: dict,
    loads: list[float],
    seeds: list[int],
    *,
    candidates: dict[str, Weights | None] = WEIGHT_CANDIDATES,
) -> list[dict]:
    topo = load_topology(base_cfg)
    entries: list[dict] = []
    idx = 0
    for load in loads:
        for seed in seeds:
            cfg = deep_merge(base_cfg, {"seed": int(seed), "traffic": {"load_scale": float(load)}})
            flows = generate_flows(cfg, topo.gs_names, seed=int(seed))
            runs = {}
            for name, w in candidates.items():
                pol = ConstantWeights(cfg, w, name)
                res = run_simulation(cfg, GARouter(cfg, seed=int(seed)), pol, topo=topo, flows=flows, seed=int(seed))
                runs[name] = res
            n_epochs = min(len(r.history) for r in runs.values())
            for ep in range(n_epochs):
                best_name = min(runs, key=lambda n: _epoch_score(runs[n].history[ep]))
                rec = runs[best_name].history[ep]
                sc = _epoch_score(rec)
                idx += 1
                w_used = rec["weights"]
                entries.append({
                    "id": f"kb-{idx:04d}",
                    "description": describe_state(rec["state"], best_name, sc),
                    "state": rec["state"],
                    "best_weights": w_used,
                    "metrics": {
                        "epoch_score": round(sc, 4),
                        "loss_rate": round(runs[best_name].summary["all"]["loss_rate"], 4),
                        "qos_violation_rate": round(runs[best_name].summary["all"]["qos_violation_rate"], 4),
                    },
                    "meta": {"load": float(load), "seed": int(seed), "epoch": ep, "policy": best_name},
                })
    return entries


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default=str(ROOT / "configs" / "experiments" / "core_leo.yaml"))
    ap.add_argument("--loads", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--duration", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "data" / "kb" / "core_leo_kb.jsonl"))
    a = ap.parse_args(argv)

    cfg = deep_merge(load_config(a.scenario), {"sim": {"duration_s": int(a.duration)}})
    entries = build_kb_entries(cfg, a.loads, a.seeds)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    print(f"Đã ghi {len(entries)} bản ghi vào {out}")


if __name__ == "__main__":
    main()
