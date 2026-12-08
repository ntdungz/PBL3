"""Đo độ nhạy trọng số trên CÙNG ảnh chụp mạng (bổ sung cho lưới trọng số của bước 4).

Chạy mô phỏng GA-Fixed bình thường; ở mỗi lời gọi route() đầu chu kỳ (mọi luồng đang hoạt động,
tải nền = 0) chạy thêm GA với từng (hệ số phạt, bộ trọng số) trên cùng mạng, cùng luồng, cùng
ứng viên, cùng seed GA, rồi so với lời giải (cùng hệ số phạt, bộ mặc định):
    diff_frac   tỉ lệ luồng chọn đường khác
    est_*       chỉ số ước lượng bằng routing/load_model (max_util, số cạnh tràn, trễ TB, vi phạm QoS)
    pen_share   phần phạt / (phạt + mục tiêu) trong fitness của lời giải
Lời giải probe không ảnh hưởng mô phỏng (mô phỏng luôn đi theo GA-Fixed với hệ số phạt gốc).

    .venv/bin/python -m experiments.probe --loads 1 2 3 4 --seeds 1 --scenarios base failure \
        --penalties 100 30 10 --sets default delay90 cong90 energy90 svc_strict balanced
Bộ trọng số lấy từ configs/experiments/sens_weights.yaml. Kết quả: results/probe/probe.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import yaml

from routing.ga_router import GARouter
from routing.load_model import evaluate_routes
from sim.config import ROOT, deep_merge
from sim.engine import run_simulation
from sim.traffic import generate_flows
from topology import load_topology
from weights.base import default_weights, fill_missing, normalize_weights
from weights.fixed import FixedWeights
from experiments.run import RunSpec, build_config, _clean
from experiments.sweep import parse_set

NOISE = "default@ga_seed2"   # cùng trọng số mặc định, khác seed GA
GRID_FILE = ROOT / "configs" / "experiments" / "sens_weights.yaml"


def penalty_cfg(cfg: dict, p: float) -> dict:
    return deep_merge(cfg, {"ga": {"penalty": {"qos_violation": p, "queue_overflow": p, "low_battery": p}}})


class ProbeRouter:
    """Router chính = GARouter(cfg); đầu chu kỳ thì chạy thêm các GA probe."""

    def __init__(self, cfg: dict, seed: int, sets: dict[str, dict | None], penalties: list[float]) -> None:
        self.cfg = cfg
        self.main = GARouter(cfg, seed=seed)
        self.last_info: dict = {}
        self.epoch_s = float(cfg["sim"]["decision_epoch_s"])
        self.sets = {k: normalize_weights(default_weights(cfg) if w is None else fill_missing(w, cfg), cfg)
                     for k, w in sets.items()}
        self.alts = {p: GARouter(penalty_cfg(cfg, p), seed=seed) for p in penalties}
        # cùng ứng viên (CandidateGenerator đã tạo với `seed`), chỉ khác seed của GA → mức nhiễu GA
        self.noise = {}
        for p in penalties:
            r = GARouter(penalty_cfg(cfg, p), seed=seed)
            r.seed = seed + 7919
            self.noise[p] = r
        self.records: list[dict] = []

    def route(self, net, flows, weights):
        out = self.main.route(net, flows, weights)
        self.last_info = self.main.last_info
        t = float(net.t)
        if flows and abs(t / self.epoch_s - round(t / self.epoch_s)) < 1e-9:
            self.records.extend(self._probe(net, flows, t))
        return out

    def _probe(self, net, flows, t: float) -> list[dict]:
        rows = []
        for p, r in self.alts.items():
            sols = {}
            for name, w in self.sets.items():
                paths = r.route(net, flows, w)
                li = r.last_info
                ev = evaluate_routes(net, flows, paths)
                obj, pen = li.get("objective") or 0.0, li.get("penalty") or 0.0
                sols[name] = paths
                rows.append({"t": t, "penalty": p, "set": name, "n_flows": len(flows),
                             "est_max_util": ev.max_util, "est_overflow_edges": ev.n_overflow_edges,
                             "est_delay_ms": ev.mean_delay_ms, "est_hops": ev.mean_hops,
                             "est_qos_viol": ev.qos_violation_rate,
                             "objective": obj, "pen": pen,
                             "pen_share": pen / (pen + obj) if pen + obj > 0 else 0.0})
            paths = self.noise[p].route(net, flows, self.sets.get("default") or default_weights(self.cfg))
            ev = evaluate_routes(net, flows, paths)
            sols[NOISE] = paths
            rows.append({"t": t, "penalty": p, "set": NOISE, "n_flows": len(flows),
                         "est_max_util": ev.max_util, "est_overflow_edges": ev.n_overflow_edges,
                         "est_delay_ms": ev.mean_delay_ms, "est_hops": ev.mean_hops,
                         "est_qos_viol": ev.qos_violation_rate, "objective": 0.0, "pen": 0.0,
                         "pen_share": float("nan")})
            ref = sols.get("default", {})
            for row in rows[-len(sols):]:
                cur = sols[row["set"]]
                ids = set(ref) | set(cur)
                row["diff_frac"] = (sum(ref.get(i) != cur.get(i) for i in ids) / len(ids)) if ids else 0.0
        return rows


def _one(args: tuple) -> list[dict]:
    scenario, load, seed, sets, penalties, duration, extra = args
    over = deep_merge({"sim": {"duration_s": duration}} if duration else {}, extra or {})
    cfg = build_config(RunSpec("GA-Fixed", load, seed, scenario, "probe", over))
    topo = load_topology(cfg)
    flows = generate_flows(cfg, topo.gs_names, seed)
    pr = ProbeRouter(cfg, seed, sets, penalties)
    t0 = time.perf_counter()
    run_simulation(cfg, pr, FixedWeights(cfg), topo=topo, flows=flows, seed=seed)
    print(f"probe {scenario} load={load:g} seed={seed}: {time.perf_counter() - t0:.0f} s", flush=True)
    return [r | {"scenario": scenario, "load": load, "seed": seed} for r in pr.records]


def _nanmean(xs: list) -> float | None:
    a = np.array([np.nan if x is None else x for x in xs], dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else None


def summarize(rows: list[dict]) -> list[dict]:
    """Trung bình theo (kịch bản, tải, hệ số phạt, bộ trọng số) qua các chu kỳ và seed."""
    keys = sorted({(r["scenario"], r["load"], r["penalty"], r["set"]) for r in rows},
                  key=lambda k: (k[0], k[1], -k[2], k[3]))
    out = []
    for k in keys:
        g = [r for r in rows if (r["scenario"], r["load"], r["penalty"], r["set"]) == k]
        out.append({"scenario": k[0], "load": k[1], "penalty": k[2], "set": k[3], "n": len(g)} |
                   {m: _nanmean([r[m] for r in g]) for m in (
                       "diff_frac", "pen_share", "est_max_util", "est_overflow_edges",
                       "est_delay_ms", "est_hops", "est_qos_viol")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loads", type=float, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="*", default=[1])
    ap.add_argument("--scenarios", nargs="*", default=["base", "failure"])
    ap.add_argument("--penalties", type=float, nargs="*", default=[100, 30, 10])
    ap.add_argument("--sets", nargs="*", default=["default", "delay90", "cong90", "energy90",
                                                  "svc_strict", "balanced"])
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè config a.b=giá_trị (vd. ga.generations=200)")
    ap.add_argument("--out", default=str(ROOT / "results" / "probe" / "probe.json"))
    a = ap.parse_args()
    grid = yaml.safe_load(GRID_FILE.read_text(encoding="utf-8"))["weight_grid"]
    sets = {k: grid[k] for k in a.sets}
    extra = parse_set(a.set)
    jobs = [(sc, l, s, sets, a.penalties, a.duration, extra) for sc in a.scenarios for l in a.loads for s in a.seeds]
    jobs.sort(key=lambda j: -j[1])
    workers = max(1, min(a.workers or (os.cpu_count() or 2) - 2, len(jobs)))
    with mp.get_context("fork").Pool(workers) as pool:
        rows = [r for part in pool.imap_unordered(_one, jobs) for r in part]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summ = summarize(rows)
    out.write_text(json.dumps(_clean({"rows": rows, "summary": summ, "args": vars(a)}), ensure_ascii=False))
    for r in summ:
        print(f"{r['scenario']:8s} load={r['load']:g} pen={r['penalty']:>5g} {r['set']:11s} "
              f"diff={r['diff_frac']*100:5.1f}% pen_share={(r['pen_share'] if r['pen_share'] is not None else float('nan')):.2f} maxU={r['est_max_util']:.2f} "
              f"ovf={r['est_overflow_edges']:5.1f} delay={r['est_delay_ms']:6.1f} hops={r['est_hops']:.2f} "
              f"qos={r['est_qos_viol']*100:5.1f}%")


if __name__ == "__main__":
    main()
