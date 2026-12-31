"""Khảo sát số đường ứng viên K (candidates.k), các tham số khác giữ nguyên.

    .venv/bin/python -m experiments.k_sweep configs/experiments/k_sweep.yaml [--stages telesat ...] [--workers 10]

Đầu ra (qua experiments.run.run_one, cùng định dạng mọi thí nghiệm khác):
    results/<name><suffix>/K<k>/<kịch bản>/<phương pháp>/load<tải>_seed<seed>.json
    results/<name>/diag.json        chất lượng từng ứng viên theo thứ tự 1..K_max (chặng "diag")
Lần chạy đã có file thì bỏ qua.
"""
from __future__ import annotations

from experiments.sweep import run_specs            # import trước numpy: đặt OMP_NUM_THREADS=1

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from core.types import is_sat
from experiments.methods import make_method
from experiments.run import RESULTS_DIR, RunSpec, build_config
from routing.base import path_edges
from sim.config import deep_merge
from sim.engine import run_simulation
from sim.traffic import generate_flows
from topology import load_topology


def stage_specs(plan: dict, stage: dict, ks: list[int]) -> list[RunSpec]:
    over = deep_merge(plan.get("overrides") or {}, {"experiment": {"weight_grid": plan["weight_grid"]}})
    over = deep_merge(over, stage.get("overrides") or {})
    return [RunSpec(stage["method"], float(l), int(s), stage["scenario"],
                    f"{plan['name']}{stage.get('suffix', '')}/K{k:02d}",
                    deep_merge(over, {"candidates": {"k": int(k)}}))
            for k in ks for l in stage["loads"] for s in stage["seeds"]]


def diagnose(spec: RunSpec) -> list[dict]:
    """Một lần chạy với K_max: ở mỗi đầu chu kỳ ghi mọi ứng viên và ứng viên được GA chọn."""
    cfg = build_config(spec)
    topo = load_topology(cfg)
    router, policy = make_method(spec.method, cfg, spec.seed)
    epoch_s = float(cfg["sim"]["decision_epoch_s"])
    rows: list[dict] = []
    inner = router.route

    def route(net, flows, weights):
        out = inner(net, flows, weights)
        if net.t > 0 and net.t % epoch_s == 0 and len(flows) > 50:
            w = router.candidates._w                                 # trễ từng cạnh lúc sinh ứng viên
            for f, cands in zip(flows, router.candidates.for_flows(net, flows)):
                if f.id not in out or not cands:
                    continue
                used: set = set()
                d0 = sum(w[e] for e in path_edges(cands[0]))
                h0 = sum(map(is_sat, cands[0]))
                for i, p in enumerate(cands, 1):
                    es = set(path_edges(p))
                    rows.append({"rank": i, "delay_ratio": sum(w[e] for e in es) / d0,
                                 "extra_hops": sum(map(is_sat, p)) - h0,
                                 "new_edge_frac": len(es - used) / len(es),   # cạnh chưa có ở ứng viên trước
                                 "chosen": p == out[f.id]})
                    used |= es
        return out

    router.route = route
    run_simulation(cfg, router, policy, topo=topo, flows=generate_flows(cfg, topo.gs_names, spec.seed), seed=spec.seed)
    return rows


def run_diag(specs: list[RunSpec], out: Path) -> None:
    load_topology(build_config(specs[0]))                 # tạo cache topo trước khi chia tiến trình
    with mp.get_context("fork").Pool(len(specs)) as pool:
        rows = [r for part in pool.map(diagnose, specs) for r in part]
    n_flows = sum(r["rank"] == 1 for r in rows)
    table = []
    for k in sorted({r["rank"] for r in rows}):
        sub = [r for r in rows if r["rank"] == k]
        table.append({"rank": k, "n": len(sub), "availability": len(sub) / n_flows,
                      **{c: float(np.mean([r[c] for r in sub])) for c in ("delay_ratio", "extra_hops", "new_edge_frac")},
                      "chosen_share": sum(r["chosen"] for r in sub) / n_flows})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n_flow_decisions": n_flows, "ranks": table}, indent=1), encoding="utf-8")
    print(f"chẩn đoán {n_flows} quyết định luồng → {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plan")
    ap.add_argument("--stages", nargs="*")
    ap.add_argument("--ks", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    plan = yaml.safe_load(Path(a.plan).read_text(encoding="utf-8"))
    ks = a.ks or plan["ks"]
    failed = 0
    for name in a.stages or list(plan["stages"]):
        st, t0 = plan["stages"][name], time.perf_counter()
        print(f"== {name}", flush=True)
        if name == "diag":
            run_diag(stage_specs(plan, st, [max(ks)]), RESULTS_DIR / plan["name"] / "diag.json")
        else:
            failed += len(run_specs(stage_specs(plan, st, ks), st.get("workers") or a.workers))
        print(f"== xong {name} trong {(time.perf_counter() - t0) / 60:.1f} phút", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
