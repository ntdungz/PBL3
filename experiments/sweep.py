"""Chạy một file thí nghiệm yaml song song bằng multiprocessing.

    .venv/bin/python -m experiments.sweep configs/experiments/phase1.yaml [--workers 10]
        [--loads 1 2] [--seeds 1] [--methods GA-Fixed DQ-Dijkstra] [--scenarios base]
        [--exp tên_khác] [--set ga.penalty.queue_overflow=30 ...] [--dry-run]

File yaml:
    name: phase1                      # thư mục results/<name>/
    scenarios: [base, failure]        # configs/experiments/<tên>.yaml
    methods: [DQ-Dijkstra, GA-Fixed]  # tên trong experiments.methods; "GA-W:*" = mọi bộ trong weight_grid
    loads: [1, 2]
    seeds: [1, 2, 3]
    overrides: {}                     # ghi đè config cho mọi lần chạy
    weight_grid: {...}                # tùy chọn, cho GA-W:<tên>; lưu vào cfg["experiment"]
    queue_modes: [FIFO, Static-Prio]  # tùy chọn: tích chéo → <phương pháp>@<chế độ>
Lần chạy đã có file kết quả thì bỏ qua. Mặc định os.cpu_count() - 2 tiến trình, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")            # trước khi import numpy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import yaml

from experiments.methods import expand_methods, uses_candidates
from experiments.run import RunSpec, build_config, run_one
from sim.config import deep_merge
from topology import load_topology

_TOPO: dict[str, object] = {}


def parse_set(items: list[str]) -> dict:
    """["a.b=1", "c=x"] → {"a": {"b": 1}, "c": "x"} (giá trị đọc bằng yaml)."""
    out: dict = {}
    for it in items or []:
        key, _, val = it.partition("=")
        d = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    return out


def load_plan(path: str | Path, args: argparse.Namespace | None = None) -> tuple[str, list[RunSpec]]:
    """Đọc file thí nghiệm → (tên, danh sách RunSpec), có áp các bộ lọc dòng lệnh."""
    plan = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    name = getattr(args, "exp", None) or plan.get("name") or Path(path).stem
    over = deep_merge(plan.get("overrides") or {}, parse_set(getattr(args, "set", None) or []))
    if plan.get("weight_grid"):
        over = deep_merge(over, {"experiment": {"weight_grid": plan["weight_grid"]}})
    scenarios = getattr(args, "scenarios", None) or plan.get("scenarios") or ["base"]
    methods = expand_methods(getattr(args, "methods", None) or plan["methods"], over.get("experiment"))
    modes = getattr(args, "queue_modes", None) or plan.get("queue_modes")
    if modes:                                             # tích chéo phương pháp × chế độ hàng đợi
        methods = [f"{m}@{q}" for m in methods for q in modes]
    loads = getattr(args, "loads", None) or plan["loads"]
    seeds = getattr(args, "seeds", None) or plan["seeds"]
    results_dir = plan.get("results_dir")
    specs = [RunSpec(m, float(l), int(s), sc, name, over, results_dir)
             for sc in scenarios for m in methods for l in loads for s in seeds]
    return name, specs


def cost(spec: RunSpec) -> float:
    """Ước lượng thời gian tương đối (để sắp xếp việc dài trước và tính ETA)."""
    dur = float((spec.overrides.get("sim") or {}).get("duration_s", 600)) / 600
    heavy = 3.0 if "gen200" in spec.method else 1.0       # GA 200 thế hệ × quần thể 100
    return dur * ((8.0 + 8.0 * spec.load) * heavy if uses_candidates(spec.method) else (0.6 + 0.3 * spec.load))


def _topo_key(cfg: dict) -> str:
    return json.dumps([cfg["constellation"], cfg["sim"]], sort_keys=True, default=str)


def _get_topo(spec: RunSpec):
    cfg = build_config(spec)
    k = _topo_key(cfg)
    if k not in _TOPO:
        _TOPO[k] = load_topology(cfg)
    return _TOPO[k]


def _work(spec: RunSpec) -> tuple[RunSpec, float, str | None, dict | None]:
    t0 = time.perf_counter()
    try:
        d = run_one(spec, topo=_get_topo(spec))
        brief = None
        if d is not None:
            s = d["summary"]["all"]
            brief = {"loss": s["loss_rate"], "qos": s["qos_violation_rate"], "delay": s["delay_ms"]}
        return spec, time.perf_counter() - t0, None, brief
    except Exception:
        return spec, time.perf_counter() - t0, traceback.format_exc(), None


def run_specs(specs: list[RunSpec], workers: int | None = None, verbose: bool = True) -> list[str]:
    """Chạy các spec chưa có kết quả. Trả về danh sách lỗi (traceback)."""
    for s in specs:                                       # kết quả cũ phải cùng config (không trộn lẫn)
        if s.out_path().exists():
            run_one(s)
    todo = [s for s in specs if not s.out_path().exists()]
    if verbose:
        print(f"{len(specs)} lần chạy, {len(specs) - len(todo)} đã có, còn {len(todo)}", flush=True)
    if not todo:
        return []
    todo.sort(key=cost, reverse=True)
    for s in todo:                                        # tạo cache topo một lần ở tiến trình cha
        _get_topo(s)
    workers = max(1, min(workers or max(1, (os.cpu_count() or 2) - 2), len(todo)))
    total_cost = sum(cost(s) for s in todo)
    done_cost, errors, t0 = 0.0, [], time.perf_counter()
    if workers == 1:
        it = map(_work, todo)
        pool = None
    else:
        pool = mp.get_context("fork").Pool(workers, maxtasksperchild=50)
        it = pool.imap_unordered(_work, todo)
    try:
        for i, (spec, dt, err, brief) in enumerate(it, 1):
            done_cost += cost(spec)
            el = time.perf_counter() - t0
            eta = el / done_cost * (total_cost - done_cost) if done_cost > 0 else float("nan")
            if err:
                errors.append(f"{spec}\n{err}")
            if verbose:
                tag = "LỖI" if err else (f"loss={brief['loss']:.4f} qos={brief['qos']:.4f}" if brief else "bỏ qua")
                print(f"[{i}/{len(todo)}] {spec.scenario}/{spec.method} load={spec.load:g} seed={spec.seed} "
                      f"{dt:5.1f}s {tag} | đã {el/60:5.1f} ph, còn ~{eta/60:5.1f} ph", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if verbose and errors:
        print(f"{len(errors)} lỗi:\n" + "\n".join(errors[:3]), file=sys.stderr)
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Chạy sweep thí nghiệm")
    ap.add_argument("plan")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--loads", type=float, nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--queue-modes", dest="queue_modes", nargs="*")
    ap.add_argument("--exp", default=None, help="ghi đè tên thí nghiệm (thư mục kết quả)")
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè config dạng a.b=giá_trị")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    name, specs = load_plan(a.plan, a)
    if a.dry_run:
        for s in specs:
            print(s.out_path(), "(có)" if s.out_path().exists() else "")
        print(f"{name}: {len(specs)} lần chạy")
        return
    t0 = time.perf_counter()
    errs = run_specs(specs, a.workers)
    print(f"xong {name} trong {(time.perf_counter() - t0)/60:.1f} phút, {len(errs)} lỗi")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
