"""Chạy MỘT lần mô phỏng (phương pháp, tải, seed, kịch bản) và ghi kết quả JSON.

    .venv/bin/python -m experiments.run --method GA-Fixed --load 2 --seed 1 --scenario failure

Đầu ra: results/<exp>/<scenario>/<method>/load<x>_seed<s>.json gồm summary, history gọn,
slot_log rút gọn, thống kê các lời gọi route() của GA, config đã trộn, hash config, seed,
commit hash (+ cờ dirty). File đã tồn tại thì bỏ qua (chạy tiếp được sau khi ngắt).

Thứ tự trộn config: default.yaml ← configs/experiments/<scenario>.yaml ← overrides
← chế độ hàng đợi của phương pháp (phần sau @) ← {seed, traffic.load_scale}. Cùng seed ⇒ cùng luồng (traffic), cùng sự cố (config), cùng
topo (không phụ thuộc seed) cho mọi phương pháp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from experiments.methods import flow_hook, is_ga, make_method, method_overrides
from core.critical import is_critical
from sim.config import ROOT, deep_merge, load_config
from sim.engine import run_simulation
from sim.traffic import generate_flows
from topology import TopologyData, load_topology

SCENARIO_DIR = ROOT / "configs" / "experiments"
RESULTS_DIR = ROOT / "results"
SLOT_KEEP = ("t", "n_active", "offered_mbps", "delivered_mbps", "loss_rate", "delay_ms",
             "queue_mean", "n_hot_sats", "n_congested_links", "n_failed_nodes", "load_ratio",
             "min_soc", "route_time_s", "n_path_changed")
CALL_KEYS = ("n_flows", "n_routed", "generations", "timed_out", "objective", "penalty", "best_fitness",
             "runtime_s", "candidates_time_s", "ga_time_s", "greedy_fitness", "ls_passes", "ls_moves")
INFO_KEEP = ("latency_ms", "fallback", "reasoning", "retrieved_ids", "congested", "switched")


@dataclass
class RunSpec:
    """Mô tả đầy đủ một lần chạy."""
    method: str
    load: float
    seed: int
    scenario: str = "base"
    exp: str = "adhoc"
    overrides: dict = field(default_factory=dict)
    results_dir: str | None = None

    def out_path(self) -> Path:
        root = Path(self.results_dir) if self.results_dir else RESULTS_DIR
        return root / self.exp / self.scenario / safe_name(self.method) / f"load{self.load:g}_seed{self.seed}.json"


def safe_name(s: str) -> str:
    return s.replace(":", "_").replace("/", "_").replace(" ", "_")


def scenario_file(scenario: str) -> Path | None:
    p = SCENARIO_DIR / f"{scenario}.yaml"
    return p if p.exists() else None


def build_config(spec: RunSpec) -> dict:
    sf = scenario_file(spec.scenario)
    if sf is None and spec.scenario != "base":
        raise FileNotFoundError(f"không có kịch bản {SCENARIO_DIR / (spec.scenario + '.yaml')}")
    cfg = deep_merge(load_config(sf, spec.overrides), method_overrides(spec.method))
    return deep_merge(cfg, {"seed": int(spec.seed), "traffic": {"load_scale": float(spec.load)}})


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def git_info() -> dict:
    def sh(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    try:
        return {"commit": sh("rev-parse", "HEAD"), "dirty": bool(sh("status", "--porcelain"))}
    except Exception:                                    # git không có / lỗi: không chặn thí nghiệm
        return {"commit": None, "dirty": None}


class RecordingRouter:
    """Bọc router: ghi lại `last_info` của GARouter sau mỗi lời gọi (thống kê GA, tỉ lệ phạt)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[dict] = []

    def route(self, net, flows, weights):
        out = self.inner.route(net, flows, weights)
        li = getattr(self.inner, "last_info", None)
        if li:
            self.calls.append({k: li.get(k) for k in CALL_KEYS} | {"t": float(net.t)})
        return out


def ga_stats(calls: list[dict], epoch_s: float) -> dict:
    """Tóm tắt các lời gọi GA: số lần hết giờ, tỉ lệ phạt/mục tiêu ở các lời gọi đầu chu kỳ."""
    if not calls:
        return {}
    epoch = [c for c in calls if abs(c["t"] / epoch_s - round(c["t"] / epoch_s)) < 1e-9
             and c.get("objective") is not None]
    obj = np.array([c["objective"] for c in epoch], dtype=float)
    pen = np.array([c["penalty"] for c in epoch], dtype=float)
    return {
        "n_calls": len(calls),
        "n_timed_out": int(sum(bool(c.get("timed_out")) for c in calls)),
        "mean_generations": float(np.mean([c.get("generations") or 0 for c in calls])),
        "epoch_calls": [{"t": c["t"], "n_flows": c["n_flows"], "objective": c["objective"],
                         "penalty": c["penalty"], "generations": c["generations"],
                         "timed_out": c["timed_out"]} for c in epoch],
        "epoch_penalty_share": float(pen.sum() / (pen.sum() + obj.sum())) if epoch else None,
        # ablation: số thế hệ thực tế, thời gian và J của TỪNG lời gọi (dạng cột cho gọn)
        "calls": {k: [_round(c.get(k)) if not isinstance(c.get(k), bool) else c.get(k) for c in calls]
                  for k in ("t", "n_routed", "generations", "timed_out", "best_fitness", "runtime_s",
                            "candidates_time_s", "ga_time_s", "ls_passes")},
        "epoch_mean_fitness": float(np.mean([c["best_fitness"] for c in epoch
                                             if c.get("best_fitness") is not None])) if epoch else None,
        "epoch_mean_fitness_per_flow": float(np.mean([c["best_fitness"] / max(c["n_routed"], 1) for c in epoch
                                                      if c.get("best_fitness") is not None])) if epoch else None,
        "epoch_mean_runtime_s": float(np.mean([c["runtime_s"] for c in epoch])) if epoch else None,
        "epoch_mean_select_s": float(np.mean([c.get("ga_time_s") or 0.0 for c in epoch])) if epoch else None,
    }


def reroute_stats(route_calls: list[dict]) -> dict:
    """Tỉ lệ luồng đổi đường ở các lần định tuyến lại đầu chu kỳ (bỏ t = 0, khi chưa luồng nào có đường)."""
    ep = [c for c in route_calls if c["kind"] == "epoch" and c.get("n_prev_routed")]
    inc = [c for c in route_calls if c["kind"] == "incremental"]
    prev = sum(c["n_prev_routed"] for c in ep)
    ch = sum(c["n_changed"] for c in ep)
    return {"epoch_n_prev": prev, "epoch_n_changed": ch,
            "epoch_change_frac": ch / prev if prev else None,
            "epoch_change_frac_each": [c["n_changed"] / c["n_prev_routed"] for c in ep],
            "incremental_n_changed": sum(c.get("n_changed", 0) for c in inc)}


def group_summary(rows: list[dict], cfg: dict) -> dict:
    """Mất gói (theo lượng Mb) và tỉ lệ vi phạm QoS của một nhóm luồng (từ flow_table)."""
    svc = cfg["traffic"]["services"]
    off = sum(r["offered_mb"] for r in rows)
    dl = sum(r["delivered_mb"] for r in rows)

    def viol(r: dict) -> bool:
        sp = svc[r["service"]]
        if sp.get("max_delay_ms") is not None and (r["delay_ms"] is None or r["delay_ms"] > sp["max_delay_ms"]):
            return True
        return sp.get("max_loss") is not None and r["loss_rate"] > sp["max_loss"]

    d = [r["delay_ms"] for r in rows if r["delay_ms"] is not None]
    return {"n_flows": len(rows), "loss_rate": 1 - dl / off if off > 0 else 0.0,
            "qos_violation_rate": float(np.mean([viol(r) for r in rows])) if rows else 0.0,
            "delay_ms": float(np.mean(d)) if d else None}


def critical_summary(flow_table: list[dict], cfg: dict) -> dict | None:
    """QoS của nhóm luồng khẩn cấp và phần còn lại (phép thử oracle ưu tiên).
    Bật bằng experiment.critical_fraction (chỉ để đo, không ảnh hưởng định tuyến)."""
    frac = float((cfg.get("experiment") or {}).get("critical_fraction") or 0.0)
    if frac <= 0:
        return None
    crit = [r for r in flow_table if is_critical(r["id"], frac)]
    rest = [r for r in flow_table if not is_critical(r["id"], frac)]
    return {"fraction": frac, "critical": group_summary(crit, cfg), "others": group_summary(rest, cfg)}


def _clean(x: Any) -> Any:
    """Đổi về kiểu JSON thuần (numpy → python, NaN/inf → None)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


def _round(v: Any, nd: int = 5) -> Any:
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return float(f"{v:.{nd}g}") if math.isfinite(v) else None
    return v


def compact_history(history: list[dict]) -> list[dict]:
    return [{"t": r["t"], "state": r["state"], "weights": r["weights"], "metrics": r["metrics"],
             "info": {k: r["info"][k] for k in INFO_KEEP if k in (r.get("info") or {})}}
            for r in history]


def run_one(spec: RunSpec, topo: TopologyData | None = None, *, force: bool = False,
            save: bool = True) -> dict | None:
    """Chạy `spec`. Trả về dict kết quả (None nếu đã có file và không `force`)."""
    out = spec.out_path()
    cfg = build_config(spec)
    if save and out.exists() and not force:
        old = json.loads(out.read_text(encoding="utf-8")).get("config_hash")
        if old != config_hash(cfg):
            raise RuntimeError(f"{out} đã có nhưng config khác (hash {old} ≠ {config_hash(cfg)}); "
                               "đổi tên thí nghiệm (--exp) hoặc xóa file / dùng force")
        return None
    t0 = time.perf_counter()
    topo = topo if topo is not None else load_topology(cfg)
    flows = generate_flows(cfg, topo.gs_names, spec.seed)
    hook = flow_hook(spec.method)
    if hook is not None:                                  # oracle: sửa luồng trước khi chạy
        flows = hook(flows, cfg)
    router, policy = make_method(spec.method, cfg, spec.seed)
    rec = RecordingRouter(router)
    res = run_simulation(cfg, rec, policy, topo=topo, flows=flows, seed=spec.seed)
    epoch_s = float(cfg["sim"]["decision_epoch_s"])
    data = {
        "spec": asdict(spec) | {"is_ga": is_ga(spec.method)},
        "summary": res.summary,
        "ga": ga_stats(rec.calls, epoch_s),
        "reroute": reroute_stats(res.route_calls),
        "critical": critical_summary(res.flow_table, cfg),
        "history": compact_history(res.history),
        "slot_log": {k: [_round(v) for v in res.slot_log[k]] for k in SLOT_KEEP if k in res.slot_log},
        "config": cfg,
        "config_hash": config_hash(cfg),
        "seed": spec.seed,
        "git": git_info(),
        "wall_s": time.perf_counter() - t0,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    data = _clean(data)
    if save:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)                                  # ghi nguyên tử: ngắt giữa chừng không để file hỏng
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", required=True)
    ap.add_argument("--load", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scenario", default="base")
    ap.add_argument("--exp", default="adhoc")
    ap.add_argument("--duration", type=float, default=None, help="ghi đè sim.duration_s")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    over = {"sim": {"duration_s": a.duration}} if a.duration else {}
    spec = RunSpec(a.method, a.load, a.seed, a.scenario, a.exp, over)
    d = run_one(spec, force=a.force)
    if d is None:
        print(f"đã có {spec.out_path()}, bỏ qua (--force để chạy lại)")
        return
    s = d["summary"]["all"]
    print(f"{spec.method} load={spec.load:g} seed={spec.seed} [{spec.scenario}] "
          f"loss={s['loss_rate']:.4f} (queue {s['loss_rate_queue']:.4f}, noroute {s['loss_rate_noroute']:.4f}) "
          f"delay={s['delay_ms']:.1f} ms qos_viol={s['qos_violation_rate']:.4f} "
          f"wall={d['wall_s']:.1f} s → {spec.out_path()}")


if __name__ == "__main__":
    main()
