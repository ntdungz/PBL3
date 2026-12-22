"""Tổng hợp và vẽ kết quả một thí nghiệm (results/<exp>/).

    .venv/bin/python -m analysis.plots results/phase1 [--timeline-loads 2 3]

Ghi:
    <exp>/runs.csv      một dòng mỗi lần chạy (metrics phẳng)
    <exp>/summary.csv   mean, std, n theo (kịch bản, phương pháp, tải)
    <exp>/plots/*.png   mean ± std theo tải (mỗi kịch bản một ô), đường thời gian quanh sự cố
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.types import SERVICE_TYPES

# thứ tự cố định → màu cố định theo phương pháp (bảng màu phân loại của skill dataviz)
METHOD_ORDER = ["Min-delay", "DQ-Dijkstra", "GA-KNN", "GA-LLM-RAG"]
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#7a5af8", "#8c8c8c"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
SCENARIO_ORDER = ["core_leo_telesat", "core_leo"]
ALL_METRICS = ["loss_rate", "loss_rate_queue", "loss_rate_noroute", "delay_ms", "jitter_ms",
               "throughput_mbps", "energy_eff_mb_per_j", "avg_hops", "qos_violation_rate"]
SVC_METRICS = ["qos_violation_rate", "loss_rate", "delay_ms"]
PLOTS = [  # (cột, nhãn trục y, hệ số nhân, log)
    ("loss_rate", "Mất gói (%)", 100, False),
    ("loss_rate_queue", "Mất gói do tràn hàng đợi (%)", 100, False),
    ("loss_rate_noroute", "Mất gói do không có đường (%)", 100, False),
    ("delay_ms", "Độ trễ TB (ms)", 1, False),
    ("jitter_ms", "Jitter (ms)", 1, False),
    ("qos_violation_rate", "Vi phạm QoS (% luồng)", 100, False),
    ("delay_sensitive.qos_violation_rate", "Vi phạm QoS delay_sensitive (%)", 100, False),
    ("bandwidth_sensitive.qos_violation_rate", "Vi phạm QoS bandwidth_sensitive (%)", 100, False),
    ("throughput_mbps", "Thông lượng (Mbps)", 1, False),
    ("energy_eff_mb_per_j", "Hiệu quả năng lượng (Mb/J)", 1, False),
    ("avg_hops", "Số chặng TB", 1, False),
    ("route_mean_s", "Thời gian route() TB mỗi lời gọi (s)", 1, True),
    ("route_epoch_mean_s", "Thời gian route() đầu chu kỳ (s)", 1, True),
]


def method_style(methods: list[str]) -> dict[str, tuple[str, str]]:
    """Màu + marker theo thứ tự cố định của phương pháp (không phụ thuộc bộ lọc)."""
    order = METHOD_ORDER + sorted(m for m in methods if m not in METHOD_ORDER)
    return {m: (PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)]) for i, m in enumerate(order)}


def iter_runs(exp_dir: Path):
    for p in sorted(Path(exp_dir).glob("*/*/load*_seed*.json")):
        yield p, json.loads(p.read_text(encoding="utf-8"))


def run_row(d: dict) -> dict:
    sp, s = d["spec"], d["summary"]
    row = {"scenario": sp["scenario"], "method": sp["method"], "load": sp["load"], "seed": sp["seed"]}
    row |= {m: s["all"].get(m) for m in ALL_METRICS}
    for svc in SERVICE_TYPES:
        row |= {f"{svc}.{m}": s["per_service"][svc].get(m) for m in SVC_METRICS}
    t = s["timing"]
    row |= {"route_mean_s": t["route_mean_s"], "route_epoch_mean_s": t["route_epoch_mean_s"],
            "decide_mean_s": t["decide_mean_s"], "wall_s": d.get("wall_s"),
            "n_low_battery_end": s["energy"]["n_low_battery_end"]}
    ga = d.get("ga") or {}
    row |= {"ga_timed_out": ga.get("n_timed_out"), "ga_penalty_share": ga.get("epoch_penalty_share"),
            "frac_congested": (np.mean([bool(h["info"].get("congested")) for h in d["history"]])
                               if d["history"] and "congested" in d["history"][0]["info"] else None)}
    return row


def load_runs(exp_dir: str | Path) -> pd.DataFrame:
    return pd.DataFrame([run_row(d) for _, d in iter_runs(Path(exp_dir))])


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """mean/std/n theo (scenario, method, load) cho mọi cột số."""
    num = [c for c in df.columns if c not in ("scenario", "method", "load", "seed")
           and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(["scenario", "method", "load"])[num]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    out["n"] = g.size()
    return out.reset_index()


def _ordered(vals, order):
    return [v for v in order if v in set(vals)] + sorted(set(vals) - set(order))


def plot_vs_load(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Một hình mỗi chỉ số: mỗi kịch bản một ô, mỗi phương pháp một đường mean ± std."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scen = _ordered(df.scenario.unique(), SCENARIO_ORDER)
    methods = _ordered(df.method.unique(), METHOD_ORDER)
    style = method_style(methods)
    files = []
    for col, label, k, logy in PLOTS:
        if col not in df or df[col].isna().all():
            continue
        fig, axes = plt.subplots(1, len(scen), figsize=(4.2 * len(scen), 3.6), sharey=True, squeeze=False)
        for ax, sc in zip(axes[0], scen):
            sub = df[df.scenario == sc]
            for m in methods:
                g = sub[sub.method == m].groupby("load")[col]
                if g.ngroups == 0:
                    continue
                mu, sd = g.mean() * k, g.std(ddof=1).fillna(0) * k
                c, mk = style[m]
                ax.errorbar(mu.index, mu.values, yerr=sd.values, color=c, marker=mk, ms=6, lw=2,
                            capsize=3, elinewidth=1, label=m)
            ax.set_title(sc, fontsize=11)
            ax.set_xlabel("load_scale")
            ax.grid(alpha=0.25, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if logy:
                ax.set_yscale("log")
        axes[0][0].set_ylabel(label)
        h, lab = axes[0][0].get_legend_handles_labels()
        ncol = min(len(lab), 3 * len(scen))   # hình 1 ô hẹp: 6 nhãn/hàng bị cắt mép
        nrow = -(-len(lab) // ncol)
        fig.legend(h, lab, loc="upper center", ncol=ncol, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.9 - 0.06 * (nrow - 1)))
        f = out_dir / f"{col.replace('.', '_')}.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f)
    return files


def plot_timeline(exp_dir: Path, out_dir: Path, scenario: str, loads: list[float],
                  events: list[float], smooth_s: int = 10) -> list[Path]:
    """Mất gói và hàng đợi TB theo thời gian (TB qua seed, trượt `smooth_s` khe)."""
    data: dict[tuple[str, float], list[pd.DataFrame]] = {}
    for _, d in iter_runs(exp_dir):
        sp = d["spec"]
        if sp["scenario"] != scenario or sp["load"] not in loads:
            continue
        data.setdefault((sp["method"], sp["load"]), []).append(pd.DataFrame(d["slot_log"]))
    if not data:
        return []
    methods = _ordered({m for m, _ in data}, METHOD_ORDER)
    style = method_style(methods)
    files = []
    for load in loads:
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True)
        for m in methods:
            runs = data.get((m, load))
            if not runs:
                continue
            avg = pd.concat(runs).groupby("t").mean(numeric_only=True)
            c, _ = style[m]
            for ax, col, k in ((axes[0], "loss_rate", 100), (axes[1], "queue_mean", 1)):
                ax.plot(avg.index, avg[col].rolling(smooth_s, min_periods=1).mean() * k, color=c, lw=2, label=m)
        axes[0].set_ylabel("Mất gói (%)")
        axes[1].set_ylabel("Hàng đợi TB / vệ tinh (gói)")
        axes[1].set_xlabel("t (s)")
        for ax in axes:
            for e in events:
                ax.axvline(e, color="#8c8c8c", ls="--", lw=1)
            ax.grid(alpha=0.25, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0].set_title(f"{scenario}, load_scale {load:g} (TB {smooth_s} s, các seed); vạch đứt = sự cố")
        axes[0].legend(ncol=3, frameon=False, fontsize=8)
        fig.tight_layout()
        f = out_dir / f"timeline_{scenario}_load{load:g}.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f)
    return files


def markdown_tables(agg: pd.DataFrame, metrics: list[tuple[str, str, float, int]]) -> str:
    """Bảng markdown "mean ± std" (hàng = phương pháp, cột = tải) cho từng (chỉ số, kịch bản)."""
    out = []
    loads = sorted(agg.load.unique())
    for col, label, k, nd in metrics:
        if f"{col}_mean" not in agg:
            continue
        for sc in _ordered(agg.scenario.unique(), SCENARIO_ORDER):
            sub = agg[agg.scenario == sc]
            out += [f"**{label} — {sc}**", "", "| phương pháp | " + " | ".join(f"tải {l:g}" for l in loads) + " |",
                    "|---|" + "---|" * len(loads)]
            for m in _ordered(sub.method.unique(), METHOD_ORDER):
                cells = []
                for l in loads:
                    r = sub[(sub.method == m) & (sub.load == l)]
                    if r.empty:
                        cells.append("–")
                        continue
                    mu, sd = r[f"{col}_mean"].iloc[0] * k, r[f"{col}_std"].iloc[0] * k
                    cells.append(f"{mu:.{nd}f} ± {0 if pd.isna(sd) else sd:.{nd}f}")
                out.append(f"| {m} | " + " | ".join(cells) + " |")
            out.append("")
    return "\n".join(out)


TABLE_METRICS = [("loss_rate", "Mất gói (%)", 100, 2), ("loss_rate_queue", "Mất gói do tràn (%)", 100, 2),
                 ("qos_violation_rate", "Vi phạm QoS (% luồng)", 100, 1), ("delay_ms", "Độ trễ (ms)", 1, 1),
                 ("energy_eff_mb_per_j", "Mb/J", 1, 3), ("avg_hops", "Số chặng", 1, 2),
                 ("route_mean_s", "Thời gian route() TB (ms)", 1000, 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("--timeline-loads", type=float, nargs="*", default=[2, 3])
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    df = load_runs(exp)
    if df.empty:
        raise SystemExit(f"không có kết quả trong {exp}")
    df.to_csv(exp / "runs.csv", index=False)
    agg = aggregate(df)
    agg.to_csv(exp / "summary.csv", index=False)
    (exp / "tables.md").write_text(markdown_tables(agg, TABLE_METRICS), encoding="utf-8")
    files = plot_vs_load(df, exp / "plots")
    for sc in df.scenario.unique():
        cfg_events = []
        for _, d in iter_runs(exp):
            if d["spec"]["scenario"] == sc:
                cfg_events = sorted({float(f["t"]) for f in d["config"].get("failures") or []}
                                    | {float(h[k]) for h in d["config"]["traffic"].get("hotspots") or []
                                       for k in ("t_start", "t_end") if k in h})
                break
        if cfg_events:
            files += plot_timeline(exp, exp / "plots", sc, a.timeline_loads, cfg_events)
    print(f"{len(df)} lần chạy → {exp/'summary.csv'}, {len(files)} hình trong {exp/'plots'}")


if __name__ == "__main__":
    main()
