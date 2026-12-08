"""Chẩn đoán tầng GA trên CÙNG ảnh chụp mạng (bước 3–4 của ablation).

Chạy mô phỏng GA-Fixed bình thường (time_limit_s = null). Ở mỗi lời gọi route() đầu chu kỳ có luồng
(t > 0: mọi luồng đang hoạt động, hàng đợi đã có trạng thái thật), trên cùng mạng, cùng luồng, cùng
K ứng viên và cùng fitness:

1. J cuối của từng cách chọn: Cand0, Random-K, Greedy-K, Greedy-K+LS, GA-gen0, GA-gen1, GA-Fixed
   (40 thế hệ), GA-gen200 (quần thể 100), và GA-Fixed+LS (1-opt chạy tiếp từ lời giải GA).
   GA-gen0/gen1/GA-Fixed lấy từ lịch sử của MỘT lần chạy 200 thế hệ quần thể 50 (cùng rng
   [seed, t_ms] như GARouter, nên tiền tố lịch sử trùng đúng với lần chạy 0/1/40 thế hệ).
2. Đường hội tụ: lịch sử fitness tốt nhất (200 thế hệ) cho quần thể 50 với mutation_rate ∈
   {0,1; 0,05; 1/N} và quần thể 100 (mutation 0,1).
3. D, C, E của mọi ứng viên của mọi luồng, với các luồng khác cố định ở lời giải GA-Fixed:
   tương quan Pearson/Spearman trong từng luồng (giữa K ứng viên) và gộp; độ trải (max−min)/trung vị;
   tỉ lệ luồng mà ứng viên tốt nhất (theo J của riêng luồng đó) đổi khi đổi bộ trọng số.

    .venv/bin/python -m experiments.ablation_probe --loads 1 2 3 4 --seeds 1 2 --scenarios base failure
Kết quả: results/ga_ablation_probe/probe.json (rows: một dòng mỗi ảnh chụp; flows: một dòng mỗi luồng).
Lời giải probe không ảnh hưởng mô phỏng.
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

from experiments.run import RunSpec, _clean, build_config
from experiments.sweep import parse_set
from ga.scheduler import FitnessEvaluator, GAParams, run_ga
from routing.ga_router import GARouter
from routing.simple_assign import flow_order, greedy_assign, local_search
from sim.config import ROOT, deep_merge
from sim.engine import run_simulation
from sim.traffic import generate_flows
from topology import load_topology
from weights.base import fill_missing
from weights.fixed import FixedWeights

OUT = ROOT / "results" / "ga_ablation_probe" / "probe.json"
PAIRS = (("D", "C"), ("D", "E"), ("C", "E"))
# bộ trọng số đồng nhất cho mọi dịch vụ, để đo "ứng viên tốt nhất có đổi khi đổi trọng số không"
ALT_WEIGHTS = {"delay90": (0.9, 0.05, 0.05), "cong90": (0.05, 0.9, 0.05), "energy90": (0.05, 0.05, 0.9),
               "balanced": (1 / 3, 1 / 3, 1 / 3)}
LS_PASSES = 20


def _rank(x: np.ndarray) -> np.ndarray:
    """Hạng trung bình (xử lý hòa), như scipy.stats.rankdata."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 1e-12 * max(1.0, np.abs(a).max() * np.abs(b).max()) else float("nan")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_rank(a), _rank(b))


def gens_to(history: list[float], q: float, final: float | None = None) -> int | None:
    """Số thế hệ đầu tiên đạt q (0..1) mức cải thiện từ thế hệ 0 tới `final` (mặc định thế hệ cuối)."""
    h = np.asarray(history, dtype=float)
    end = h[-1] if final is None else final
    tot = h[0] - end
    if tot <= 1e-12:
        return 0
    hit = np.flatnonzero(h[0] - h >= q * tot - 1e-12)
    return int(hit[0]) if hit.size else None


def _ga(ev: FitnessEvaluator, cfg: dict, seed: int, t: float, **over) -> tuple[np.ndarray, list[float]]:
    p = GAParams.from_cfg(deep_merge(cfg, {"ga": {"time_limit_s": None, **over}}))
    res = run_ga(ev, np.random.default_rng([seed, int(round(t * 1000))]), p)
    return res.best, res.history


def per_flow_components(ev: FitnessEvaluator, context: np.ndarray) -> dict[str, np.ndarray]:
    """D, C, E, phạt của từng ứng viên của từng luồng khi các luồng khác giữ `context`. Mảng (N, K), NaN nếu thiếu."""
    N, K = ev.n_flows, ev.k_max
    out = {k: np.full((N, K), np.nan) for k in ("D", "C", "E", "pen")}
    p = ev.params
    for i in range(N):
        k = int(ev.n_cand[i])
        pop = np.repeat(context[None, :], k, axis=0)
        pop[:, i] = np.arange(k)
        _, det = ev.evaluate(pop, details=True)
        out["D"][i, :k] = det["D"][:, i]
        out["C"][i, :k] = det["C"][:, i]
        out["E"][i, :k] = det["E"][:, i]
        out["pen"][i, :k] = (p.pen_qos * det["pen_qos"][:, i] + p.pen_overflow * det["n_overflow"][:, i]
                             + p.pen_battery * det["n_low_battery"][:, i])
    return out


def correlation_rows(ev: FitnessEvaluator, comp: dict[str, np.ndarray]) -> tuple[list[dict], dict]:
    """Một dòng mỗi luồng (≥ 3 ứng viên): tương quan trong luồng, độ trải, ứng viên tốt nhất theo bộ trọng số."""
    rows = []
    for i in range(ev.n_flows):
        k = int(ev.n_cand[i])
        if k < 3:
            continue
        v = {c: comp[c][i, :k] for c in ("D", "C", "E")}
        pen = comp["pen"][i, :k]
        r: dict = {"service_w": ev.W[i].tolist(), "rate_mbps": ev.rate_flow[i] / 1e6, "k": k}
        for a, b in PAIRS:
            r[f"pear_{a}{b}"] = _pearson(v[a], v[b])
            r[f"spear_{a}{b}"] = _spearman(v[a], v[b])
        for c in ("D", "C", "E"):
            med = float(np.median(v[c]))
            r[f"spread_{c}"] = float((v[c].max() - v[c].min()) / med) if med > 1e-12 else float("nan")
        X = np.stack([v["D"], v["C"], v["E"]], axis=1)                 # (k, 3)
        base_obj = X @ ev.W[i]
        best = int(np.argmin(base_obj + pen))
        best_obj = int(np.argmin(base_obj))
        r["pen_any"] = bool((pen > 0).any())
        r["obj_spread"] = float((base_obj.max() - base_obj.min()) / np.median(base_obj))
        for name, w in ALT_WEIGHTS.items():
            o = X @ np.asarray(w)
            r[f"switch_{name}"] = int(np.argmin(o + pen)) != best           # có tính phạt (như GA thấy)
            r[f"switch_obj_{name}"] = int(np.argmin(o)) != best_obj        # chỉ phần mục tiêu
        rows.append(r)
    # tương quan gộp trên mọi (luồng, ứng viên)
    m = ~np.isnan(comp["D"])
    flat = {c: comp[c][m] for c in ("D", "C", "E")}
    pooled = {}
    for a, b in PAIRS:
        pooled[f"pear_{a}{b}"] = _pearson(flat[a], flat[b])
        pooled[f"spear_{a}{b}"] = _spearman(flat[a], flat[b])
    return rows, pooled


class AblationProbe:
    """Router chính = GARouter(cfg) (mô phỏng đi theo GA-Fixed); đầu chu kỳ chạy thêm phép đo."""

    def __init__(self, cfg: dict, seed: int, mutations: list[str]) -> None:
        self.cfg = cfg
        self.seed = seed
        self.main = GARouter(cfg, seed=seed)
        self.last_info: dict = {}
        self.epoch_s = float(cfg["sim"]["decision_epoch_s"])
        self.mutations = mutations
        self.rows: list[dict] = []
        self.flow_rows: list[dict] = []
        self.histories: list[dict] = []

    def route(self, net, flows, weights):
        out = self.main.route(net, flows, weights)
        self.last_info = self.main.last_info
        t = float(net.t)
        if flows and t > 0 and abs(t / self.epoch_s - round(t / self.epoch_s)) < 1e-9:
            self._probe(net, flows, weights, t, out)
        return out

    def _probe(self, net, flows, weights, t: float, main_out: dict) -> None:
        cfg = self.cfg
        cands_all = self.main.candidates.for_flows(net, flows)          # cache: cùng ứng viên với GA chính
        pairs = [(f, c) for f, c in zip(flows, cands_all) if c]
        if len(pairs) < 2:
            return
        fl, cands = [p[0] for p in pairs], [p[1] for p in pairs]
        ev = FitnessEvaluator(net, fl, cands, fill_missing(weights, cfg), cfg)
        N = ev.n_flows
        J = lambda g: float(ev.evaluate(g[None, :])[0])                 # noqa: E731
        det = lambda g: ev.evaluate(g[None, :], details=True)[1]        # noqa: E731
        sols: dict[str, np.ndarray] = {}
        timing: dict[str, float] = {}

        t0 = time.perf_counter()
        sols["Cand0"] = np.zeros(N, dtype=np.int64)
        rng = np.random.default_rng([self.seed, int(round(t * 1000))])
        sols["Random-K"] = np.floor(rng.random(N) * ev.n_cand).astype(np.int64)
        order = flow_order(ev, str(((cfg.get("routing_baselines") or {}).get("greedy") or {}).get("order", "rate_desc")))
        t0 = time.perf_counter()
        sols["Greedy-K"] = greedy_assign(ev, order)
        timing["Greedy-K"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        sols["Greedy-K+LS"], ls_passes, ls_moves = local_search(ev, sols["Greedy-K"], order, LS_PASSES, 1e-9)
        timing["Greedy-K+LS"] = timing["Greedy-K"] + time.perf_counter() - t0

        hist: dict[str, list[float]] = {}
        g_def = int(cfg["ga"]["generations"])
        for mname in self.mutations:
            mr = 1.0 / N if mname == "1/N" else float(mname)
            t0 = time.perf_counter()
            best, h = _ga(ev, cfg, self.seed, t, generations=200, mutation_rate=mr)
            timing[f"ga200_m{mname}"] = time.perf_counter() - t0
            hist[f"p50_m{mname}"] = h
            if mname == "0.1":
                sols["GA-gen200-p50"] = best
        t0 = time.perf_counter()
        best100, h100 = _ga(ev, cfg, self.seed, t, generations=200, population=100)
        timing["GA-gen200"] = time.perf_counter() - t0
        hist["p100_m0.1"] = h100
        sols["GA-gen200"] = best100
        # GA-gen0 / gen1 / GA-Fixed: chạy lại đúng số thế hệ (rẻ) để có cá thể, kiểm tra trùng lịch sử
        for name, g in (("GA-gen0", 0), ("GA-gen1", 1), ("GA-Fixed", g_def)):
            t0 = time.perf_counter()
            sols[name], h = _ga(ev, cfg, self.seed, t, generations=g)
            timing[name] = time.perf_counter() - t0
            assert abs(h[-1] - hist["p50_m0.1"][g]) <= 1e-9 * max(1.0, abs(h[-1])), "tiền tố lịch sử GA phải trùng"
        t0 = time.perf_counter()
        sols["GA-Fixed+LS"], ga_ls_passes, ga_ls_moves = local_search(ev, sols["GA-Fixed"], order, LS_PASSES, 1e-9)
        timing["GA-Fixed+LS"] = timing["GA-Fixed"] + time.perf_counter() - t0
        # lời giải GA chính của mô phỏng phải trùng GA-Fixed của probe (cùng ứng viên, cùng rng)
        main_same = all(main_out.get(f.id) == c[int(sols["GA-Fixed"][i])] for i, (f, c) in enumerate(zip(fl, cands)))

        row = {"t": t, "n_flows": N, "mean_cand": float(ev.n_cand.mean()), "main_matches_probe": main_same,
               "ls_passes": ls_passes, "ls_moves": ls_moves, "ga_ls_passes": ga_ls_passes, "ga_ls_moves": ga_ls_moves}
        for name, g in sols.items():
            d = det(g)
            row[f"J_{name}"] = J(g)
            row[f"obj_{name}"] = float(d["objective"][0])
            row[f"pen_{name}"] = float(d["penalty"][0])
            row[f"ovf_{name}"] = float(d["n_overflow"][0].sum())
            row[f"qos_{name}"] = float((d["pen_qos"][0] > 0).mean())
            row[f"delay_{name}"] = float(d["delay_s"][0].mean() * 1e3)
            row[f"diff_vs_GA-Fixed_{name}"] = float((g != sols["GA-Fixed"]).mean())
        row |= {f"time_{k}": v for k, v in timing.items()}
        for k, h in hist.items():
            row[f"gens95_{k}"] = gens_to(h, 0.95)
            row[f"gens99_{k}"] = gens_to(h, 0.99)
            row[f"J40_{k}"] = h[min(g_def, len(h) - 1)]
            row[f"J200_{k}"] = h[-1]
        # GA 40 thế hệ đạt bao nhiêu phần mức cải thiện của 200 thế hệ (quần thể 100)?
        ref = min(hist["p100_m0.1"][-1], hist["p50_m0.1"][-1])
        h50 = hist["p50_m0.1"]
        row["frac_improve_gen40"] = float((h50[0] - h50[g_def]) / (h50[0] - ref)) if h50[0] - ref > 1e-12 else 1.0
        self.histories.append({"t": t, "N": N} | {k: list(map(float, h)) for k, h in hist.items()})

        comp = per_flow_components(ev, sols["GA-Fixed"])
        frows, pooled = correlation_rows(ev, comp)
        row |= {f"pooled_{k}": v for k, v in pooled.items()}
        self.rows.append(row)
        self.flow_rows.extend(r | {"t": t} for r in frows)


def _one(args: tuple) -> dict:
    scenario, load, seed, duration, extra, mutations = args
    over = deep_merge({"ga": {"time_limit_s": None}}, extra or {})
    if duration:
        over = deep_merge(over, {"sim": {"duration_s": duration}})
    cfg = build_config(RunSpec("GA-Fixed", load, seed, scenario, "ga_ablation_probe", over))
    topo = load_topology(cfg)
    flows = generate_flows(cfg, topo.gs_names, seed)
    pr = AblationProbe(cfg, seed, mutations)
    t0 = time.perf_counter()
    run_simulation(cfg, pr, FixedWeights(cfg), topo=topo, flows=flows, seed=seed)
    print(f"probe {scenario} load={load:g} seed={seed}: {len(pr.rows)} ảnh chụp, {time.perf_counter() - t0:.0f} s", flush=True)
    tag = {"scenario": scenario, "load": load, "seed": seed}
    return {"rows": [r | tag for r in pr.rows], "flows": [r | tag for r in pr.flow_rows],
            "histories": [h | tag for h in pr.histories]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--loads", type=float, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--scenarios", nargs="*", default=["base", "failure"])
    ap.add_argument("--mutations", nargs="*", default=["0.1", "0.05", "1/N"])
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè config a.b=giá_trị")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if "0.1" not in a.mutations:
        a.mutations = ["0.1", *a.mutations]
    extra = parse_set(a.set)
    jobs = [(sc, l, s, a.duration, extra, a.mutations) for sc in a.scenarios for l in a.loads for s in a.seeds]
    jobs.sort(key=lambda j: -j[1])
    workers = max(1, min(a.workers or (os.cpu_count() or 2) - 2, len(jobs)))
    if workers == 1:
        parts = list(map(_one, jobs))
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = list(pool.imap_unordered(_one, jobs))
    data = {k: [r for p in parts for r in p[k]] for k in ("rows", "flows", "histories")}
    data["args"] = vars(a)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(data), ensure_ascii=False))
    print(f"→ {out}: {len(data['rows'])} ảnh chụp, {len(data['flows'])} luồng")


if __name__ == "__main__":
    main()
