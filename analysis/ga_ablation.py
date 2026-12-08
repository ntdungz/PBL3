"""Phân tích ablation tầng GA: sweep `ga_ablation`, probe trên ảnh chụp, chi phí đổi đường.

    .venv/bin/python -m analysis.ga_ablation results/ga_ablation \
        [--probe results/ga_ablation_probe/probe.json] [--reroute results/ga_reroute_p0.2 ...] \
        [--fig-dir docs/figures/ga_ablation]

Ghi: <exp>/ablation_runs.csv, <exp>/ablation_tables.md, hình vào --fig-dir.
Hiệu so với GA-Fixed tính theo cặp seed (cùng luồng, cùng sự cố); phương pháp chạy dưới Static-Prio
so với GA-Fixed@Static-Prio. t = mean/(sd/√n) của hiệu cặp.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.plots import PALETTE, SCENARIO_ORDER, iter_runs  # noqa: E402
from analysis.queue_prio import run_row as prio_row  # noqa: E402
from experiments.methods import split_method  # noqa: E402

CHAIN = ["DQ-Dijkstra", "Cand0", "Random-K", "Greedy-K", "Greedy-K+LS", "GA-gen0", "GA-gen1", "GA-Fixed", "GA-gen200"]
HYBRID = ["GA-Seed", "GA-MutN", "GA-LS", "GA-Hybrid"]          # GA lai: từng cải tiến + cả ba
HYBRID_PLOT = ["GA-Fixed", "GA-Seed", "GA-MutN", "GA-LS", "GA-Hybrid", "Greedy-K+LS"]
PRIO = ["Greedy-K+LS@Static-Prio", "GA-Fixed@Static-Prio", "GA-Hybrid@Static-Prio"]
ORDER = CHAIN + HYBRID + PRIO
PROBE_METHODS = ["Cand0", "Random-K", "Greedy-K", "Greedy-K+LS", "GA-gen0", "GA-gen1", "GA-Fixed",
                 "GA-gen200", "GA-Fixed+LS"]
KEY = ["scenario", "method", "load"]
METRICS = [  # (cột, nhãn, hệ số, số lẻ)
    ("score", "score (%)", 100, 2), ("score_eq", "score_eq (%)", 100, 2),
    ("loss_queue", "mất gói tràn (%)", 100, 2), ("delay", "trễ (ms)", 1, 1), ("jitter", "jitter (ms)", 1, 2),
    ("hops", "số chặng", 1, 2), ("route_epoch_ms", "route() đầu chu kỳ (ms)", 1, 0),
    ("J_flow", "J/luồng (quỹ đạo riêng)", 1, 3), ("reroute", "đổi đường đầu chu kỳ (%)", 100, 1),
]


# ---------------------------------------------------------------- sweep
def scenarios_of(df: pd.DataFrame) -> list[str]:
    """Kịch bản theo thứ tự cố định (base, failure, hotspot), kịch bản khác (vd. telesat) xếp sau theo tên."""
    have = set(df.scenario)
    return [s for s in SCENARIO_ORDER if s in have] + sorted(have - set(SCENARIO_ORDER))


def run_row(d: dict) -> dict:
    r = prio_row(d)
    s, ga, rr = d["summary"]["all"], d.get("ga") or {}, d.get("reroute") or {}
    t = d["summary"]["timing"]
    r |= {"method": d["spec"]["method"], "loss_queue": s["loss_rate_queue"], "loss_noroute": s["loss_rate_noroute"],
          "delay": s["delay_ms"], "jitter": s["jitter_ms"], "hops": s["avg_hops"],
          "energy_eff": s["energy_eff_mb_per_j"], "route_ms": t["route_mean_s"] * 1e3,
          "route_epoch_ms": t["route_epoch_mean_s"] * 1e3, "J_flow": ga.get("epoch_mean_fitness_per_flow"),
          "select_epoch_ms": (ga.get("epoch_mean_select_s") or 0.0) * 1e3 if ga else None,
          "gens_mean": ga.get("mean_generations"), "timed_out": ga.get("n_timed_out"),
          "reroute": rr.get("epoch_change_frac"),
          "reroute_penalty": float((d.get("config") or {}).get("ga", {}).get("reroute_penalty", 0.0) or 0.0)}
    return r


def load_runs(exp_dir: str | Path) -> pd.DataFrame:
    df = pd.DataFrame([run_row(d) for _, d in iter_runs(Path(exp_dir))])
    for c in ("J_flow", "select_epoch_ms", "gens_mean", "timed_out", "reroute"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def ref_of(method: str) -> str:
    mode = split_method(method)[1]
    return "GA-Fixed" if mode in (None, "FIFO") else f"GA-Fixed@{mode}"


def paired_vs_ref(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mỗi (kịch bản, phương pháp, tải): mean, và Δ/t cặp so với GA-Fixed cùng chế độ hàng đợi."""
    idx = df.set_index(["scenario", "method", "load", "seed"]).sort_index()
    out = []
    for (sc, m, l), g in df.groupby(KEY):
        row = {"scenario": sc, "method": m, "load": l, "n": len(g)}
        ref = ref_of(m)
        try:
            r = idx.loc[(sc, ref, l)]
        except KeyError:
            r = None
        for c in cols:
            row[c] = g[c].mean()
            if r is None or m == ref:
                row[f"{c}_d"], row[f"{c}_t"] = (0.0, np.nan) if m == ref else (np.nan, np.nan)
                continue
            j = g.set_index("seed")[c].to_frame("v").join(r[c].rename("r"), how="inner")
            d = (j["v"] - j["r"]).astype(float)
            sd = d.std(ddof=1)
            row[f"{c}_d"] = d.mean()
            row[f"{c}_t"] = float(d.mean() / (sd / np.sqrt(len(d)))) if len(d) > 1 and sd > 0 else np.nan
        out.append(row)
    p = pd.DataFrame(out)
    p["_o"] = p.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    p["_s"] = p.scenario.map({s: i for i, s in enumerate(scenarios_of(p))})
    return p.sort_values(["_s", "_o", "load"]).drop(columns=["_o", "_s"])


def _cell(r, c: str, k: float, nd: int, with_d: bool = True) -> str:
    v = r[c]
    if pd.isna(v):
        return "–"
    s = f"{v * k:.{nd}f}"
    if with_d and not pd.isna(r.get(f"{c}_d")) and r["method"] != ref_of(r["method"]):
        t = r.get(f"{c}_t")
        s += f" ({r[f'{c}_d'] * k:+.{nd}f}, t={t:.1f})" if not pd.isna(t) else f" ({r[f'{c}_d'] * k:+.{nd}f})"
    return s


def chain_table(p: pd.DataFrame, col: str, label: str, k: float = 100, nd: int = 2) -> str:
    """Hàng = phương pháp, cột = (kịch bản, tải); ô = mean (Δ so với GA-Fixed, t)."""
    cols = [(sc, l) for sc in scenarios_of(p) for l in sorted(p[p.scenario == sc].load.unique())]
    lines = [f"#### {label}: mean (Δ so với GA-Fixed cùng hàng đợi, t cặp)", "",
             "| phương pháp | " + " | ".join(f"{sc} tải {l:g}" for sc, l in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for m in [m for m in ORDER if m in set(p.method)]:
        cells = []
        for sc, l in cols:
            r = p[(p.method == m) & (p.scenario == sc) & (p.load == l)]
            cells.append(_cell(r.iloc[0], col, k, nd) if len(r) else "–")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def metrics_table(p: pd.DataFrame, scenario: str, load: float) -> str:
    q = p[(p.scenario == scenario) & (p.load == load)]
    lines = [f"#### {scenario}, tải {load:g}: các chỉ số (mean 5 seed; Δ, t so với GA-Fixed)", "",
             "| phương pháp | " + " | ".join(l for _, l, _, _ in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for m in [m for m in ORDER if m in set(q.method)]:
        r = q[q.method == m].iloc[0]
        lines.append(f"| {m} | " + " | ".join(_cell(r, c, k, nd, with_d=c in ("score", "score_eq", "jitter"))
                                             for c, _, k, nd in METRICS) + " |")
    return "\n".join(lines) + "\n"


def timing_table(df: pd.DataFrame) -> str:
    """Thời gian theo phương pháp × tải (TB qua kịch bản và seed)."""
    lines = ["#### Thời gian (TB qua kịch bản, seed; chạy song song 10 tiến trình)", "",
             "| phương pháp | tải | route() TB (ms) | route() đầu chu kỳ (ms) | phần chọn đường đầu chu kỳ (ms) | số thế hệ TB | hết giờ | một lần chạy (s) |",
             "|---|---|---|---|---|---|---|---|"]
    g = df.groupby(["method", "load"])[["route_ms", "route_epoch_ms", "select_epoch_ms", "gens_mean", "timed_out", "wall_s"]].mean()
    for m in [m for m in ORDER if m in set(df.method)]:
        for l in sorted(df.load.unique()):
            if (m, l) not in g.index:
                continue
            r = g.loc[(m, l)]
            f = lambda v, nd=1: "–" if pd.isna(v) else f"{v:.{nd}f}"   # noqa: E731
            lines.append(f"| {m} | {l:g} | {f(r.route_ms)} | {f(r.route_epoch_ms, 0)} | {f(r.select_epoch_ms)} | "
                         f"{f(r.gens_mean)} | {f(r.timed_out, 0)} | {f(r.wall_s, 0)} |")
    return "\n".join(lines) + "\n"


def plot_chain(p: pd.DataFrame, fig_dir: Path, col: str = "score", ylabel: str = "score = mất gói + vi phạm QoS (%)",
               k: float = 100, methods: list[str] | None = None, tag: str = "chain") -> Path | None:
    """Đường theo chuỗi phương pháp (trục x), mỗi tải một đường; `k` = hệ số nhân (100 cho tỉ lệ, 1 cho ms)."""
    scen = scenarios_of(p)
    chain = [m for m in (methods or CHAIN) if m in set(p.method)]
    if len(chain) < 2:
        return None
    fig, axes = plt.subplots(1, len(scen), figsize=(6.2 * len(scen), 4.2), sharey=True, squeeze=False)
    x = np.arange(len(chain))
    for ax, sc in zip(axes[0], scen):
        for i, l in enumerate(sorted(p.load.unique())):
            q = p[(p.scenario == sc) & (p.load == l)].set_index("method").reindex(chain)
            ax.plot(x, q[col] * k, marker="o", color=PALETTE[i % len(PALETTE)], label=f"tải {l:g}", lw=1.8)
        ax.set_xticks(x, chain, rotation=35, ha="right", fontsize=8)
        ax.set_title(sc)
        ax.grid(alpha=0.3)
        if "GA-Fixed" in chain:
            ax.axvline(chain.index("GA-Fixed"), color="#8c8c8c", ls=":", lw=1)
    axes[0][0].set_ylabel(ylabel)
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"{tag}_{col}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- probe
def probe_frames(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return pd.DataFrame(d["rows"]), pd.DataFrame(d["flows"]), d["histories"]


def snapshot_gap(rows: pd.DataFrame) -> pd.DataFrame:
    """Khoảng cách chuẩn hóa tới lời giải tốt nhất đã biết trên cùng ảnh chụp:
    gap = (J_m − J_best)/(J_Cand0 − J_best): 0 = tốt nhất đã biết, 1 = ngang Cand0."""
    js = rows[[f"J_{m}" for m in PROBE_METHODS]].to_numpy(float)
    best = np.nanmin(js, axis=1)
    rng = np.maximum(rows["J_Cand0"].to_numpy(float) - best, 1e-12)
    out = rows[["scenario", "load", "seed", "t", "n_flows"]].copy()
    for m in PROBE_METHODS:
        out[f"gap_{m}"] = (rows[f"J_{m}"] - best) / rng
        out[f"Jf_{m}"] = rows[f"J_{m}"] / rows["n_flows"]
        out[f"best_{m}"] = rows[f"J_{m}"] <= best * (1 + 1e-9) + 1e-9
    return out


def snapshot_table(rows: pd.DataFrame) -> str:
    g = snapshot_gap(rows)
    lines = [f"#### J cuối trên cùng ảnh chụp mạng (probe; trung vị qua các ảnh chụp; kịch bản: {', '.join(scenarios_of(g))})", "",
             "gap = (J − J_tốt nhất đã biết)/(J_Cand0 − J_tốt nhất); 0 = tốt nhất, 1 = ngang Cand0. "
             "J/luồng = trung vị J/N. \"thắng\" = % ảnh chụp mà phương pháp đạt J tốt nhất.", "",
             "| phương pháp | " + " | ".join(f"tải {l:g}: gap / J/luồng / thắng" for l in sorted(g.load.unique())) + " |",
             "|---|" + "---|" * g.load.nunique()]
    for m in PROBE_METHODS:
        cells = []
        for l in sorted(g.load.unique()):
            q = g[g.load == l]
            cells.append(f"{q[f'gap_{m}'].median():.3f} / {q[f'Jf_{m}'].median():.2f} / {q[f'best_{m}'].mean() * 100:.0f}%")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    n = g.groupby("load").size()
    lines.append("")
    lines.append("Số ảnh chụp mỗi tải: " + ", ".join(f"{l:g}: {c}" for l, c in n.items())
                 + f"; số luồng TB: " + ", ".join(f"{l:g}: {g[g.load == l].n_flows.mean():.0f}" for l in n.index))
    return "\n".join(lines) + "\n"


def convergence_table(rows: pd.DataFrame) -> str:
    variants = [c[len("gens95_"):] for c in rows.columns if c.startswith("gens95_")]
    lines = ["#### Hội tụ của GA (probe; trung vị qua các ảnh chụp)", "",
             "gens95/99 = số thế hệ để đạt 95/99% mức cải thiện của CHÍNH lần chạy 200 thế hệ đó. "
             "J40/J200 = J sau 40/200 thế hệ chia cho J sau 200 thế hệ của cấu hình p50_m0.1 (GA-Fixed chạy tiếp).", "",
             "| tải | cấu hình | gens95 | gens99 | J40 / J200(p50_m0.1) | J200 / J200(p50_m0.1) |", "|---|---|---|---|---|---|"]
    for l in sorted(rows.load.unique()):
        q = rows[rows.load == l]
        ref = q["J200_p50_m0.1"]
        for v in variants:
            lines.append(f"| {l:g} | {v} | {q[f'gens95_{v}'].median():.0f} | {q[f'gens99_{v}'].median():.0f} | "
                         f"{(q[f'J40_{v}'] / ref).median():.3f} | {(q[f'J200_{v}'] / ref).median():.3f} |")
    fr = rows.groupby("load")["frac_improve_gen40"].median()
    lines += ["", "Phần mức cải thiện (so với tốt nhất của hai lần chạy 200 thế hệ) mà GA-Fixed (40 thế hệ) đạt được: "
              + ", ".join(f"tải {l:g}: {v * 100:.0f}%" for l, v in fr.items())]
    return "\n".join(lines) + "\n"


def correlation_table(flows: pd.DataFrame, rows: pd.DataFrame) -> str:
    pairs = ["DC", "DE", "CE"]
    lines = ["#### D, C, E trong từng luồng (các luồng khác cố định ở lời giải GA-Fixed)", "",
             "Pearson/Spearman giữa K ứng viên của một luồng: trung bình (trung vị). Gộp = trên mọi (luồng, ứng viên) của ảnh chụp, TB qua ảnh chụp. "
             "Độ trải = (max − min)/trung vị, trung vị qua luồng. \"đổi\" = % luồng có ứng viên tốt nhất (J riêng của luồng, gồm phạt) đổi khi thay bộ trọng số mặc định bằng bộ đồng nhất 0,9/0,05/0,05.", "",
             "| tải | " + " | ".join(f"Pearson {p}" for p in pairs) + " | " + " | ".join(f"Spearman {p}" for p in pairs)
             + " | gộp Pearson DC/DE/CE | độ trải D / C / E | đổi: delay90 / cong90 / energy90 | luồng có phạt |",
             "|---|" + "---|" * 10]
    for l in sorted(flows.load.unique()):
        f = flows[flows.load == l]
        r = rows[rows.load == l]
        cell = lambda c: f"{f[c].mean():.2f} ({f[c].median():.2f})"   # noqa: E731
        lines.append(
            f"| {l:g} | " + " | ".join(cell(f"pear_{p}") for p in pairs) + " | "
            + " | ".join(cell(f"spear_{p}") for p in pairs) + " | "
            + " / ".join(f"{r[f'pooled_pear_{p}'].mean():.2f}" for p in pairs) + " | "
            + " / ".join(f"{f[f'spread_{c}'].median():.2f}" for c in "DCE") + " | "
            + " / ".join(f"{f[f'switch_{w}'].mean() * 100:.0f}%" for w in ("delay90", "cong90", "energy90")) + " | "
            + f"{f['pen_any'].mean() * 100:.0f}% |")
    return "\n".join(lines) + "\n"


def plot_convergence(hist: list[dict], fig_dir: Path, g_def: int = 40) -> Path:
    """Fitness tốt nhất chuẩn hóa về [0, 1] giữa thế hệ 0 và thế hệ 200 (1 = ban đầu, 0 = cuối)."""
    loads = sorted({h["load"] for h in hist})
    variants = [("p50_m0.1", "quần thể 50, mutation 0,1 (GA-Fixed)"), ("p50_m0.05", "quần thể 50, mutation 0,05"),
                ("p50_m1/N", "quần thể 50, mutation 1/N"), ("p100_m0.1", "quần thể 100, mutation 0,1")]
    fig, axes = plt.subplots(1, len(loads), figsize=(4.0 * len(loads), 3.6), sharey=True, squeeze=False)
    for ax, l in zip(axes[0], loads):
        hs = [h for h in hist if h["load"] == l]
        for i, (v, lab) in enumerate(variants):
            arr = []
            for h in hs:
                a = np.asarray(h.get(v) or [], float)
                if a.size and a[0] - a[-1] > 1e-12:
                    arr.append((a - a[-1]) / (a[0] - a[-1]))
            if not arr:
                continue
            A = np.vstack(arr)
            g = np.arange(A.shape[1])
            ax.plot(g, np.median(A, axis=0), color=PALETTE[i], lw=1.8, label=lab)
            ax.fill_between(g, np.percentile(A, 25, axis=0), np.percentile(A, 75, axis=0), color=PALETTE[i], alpha=0.12)
        ax.axvline(g_def, color="#8c8c8c", ls=":", lw=1)
        ax.set_title(f"tải {l:g} ({len(hs)} ảnh chụp)")
        ax.set_xlabel("thế hệ")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("fitness tốt nhất, chuẩn hóa\n(1 = thế hệ 0, 0 = thế hệ 200)")
    axes[0][-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "convergence.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_snapshot_gap(rows: pd.DataFrame, fig_dir: Path) -> Path:
    g = snapshot_gap(rows)
    loads = sorted(g.load.unique())
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / len(loads)
    x = np.arange(len(PROBE_METHODS))
    for i, l in enumerate(loads):
        q = g[g.load == l]
        med = [q[f"gap_{m}"].median() for m in PROBE_METHODS]
        lo = [q[f"gap_{m}"].quantile(0.25) for m in PROBE_METHODS]
        hi = [q[f"gap_{m}"].quantile(0.75) for m in PROBE_METHODS]
        ax.bar(x + (i - (len(loads) - 1) / 2) * w, med, w, color=PALETTE[i], label=f"tải {l:g}",
               yerr=[np.subtract(med, lo), np.subtract(hi, med)], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x, PROBE_METHODS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("gap chuẩn hóa tới J tốt nhất\n(0 = tốt nhất, 1 = Cand0)")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(frameon=False, fontsize=8, ncol=len(loads))
    fig.tight_layout()
    out = fig_dir / "snapshot_gap.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- chi phí đổi đường
def reroute_table(base: pd.DataFrame, dirs: list[str]) -> str:
    """So phạt đổi đường p > 0 (mỗi thư mục một giá trị) với p = 0 (cùng phương pháp/tải/seed trong sweep chính)."""
    parts = [load_runs(d) for d in dirs]
    parts = [x for x in parts if not x.empty]
    if not parts:
        return ""
    alt = pd.concat(parts, ignore_index=True).assign(penalty=lambda x: x["reroute_penalty"])
    keys = alt[["scenario", "method", "load", "seed"]].drop_duplicates()
    b0 = base.merge(keys, on=["scenario", "method", "load", "seed"]).assign(penalty=0.0)
    df = pd.concat([b0, alt], ignore_index=True)
    cols = [("reroute", "đổi đường (%)", 100, 1), ("jitter", "jitter (ms)", 1, 2), ("loss_rate_all", "mất gói (%)", 100, 2),
            ("score", "score (%)", 100, 2), ("score_eq", "score_eq (%)", 100, 2), ("J_flow", "J/luồng", 1, 3)]
    df["loss_rate_all"] = df["all_loss"]
    lines = ["#### Chi phí đổi đường (base; mean 3 seed; Δ so với phạt 0, t cặp)", "",
             "| phương pháp | tải | phạt | " + " | ".join(l for _, l, _, _ in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for (m, l), g in df.groupby(["method", "load"]):
        ref = g[g.penalty == 0].set_index("seed")
        for p, q in g.groupby("penalty"):
            q = q.set_index("seed")
            cells = []
            for c, _, k, nd in cols:
                v = q[c].mean() * k
                if p == 0:
                    cells.append(f"{v:.{nd}f}")
                    continue
                d = (q[c] - ref[c]).dropna().astype(float)
                sd = d.std(ddof=1)
                t = d.mean() / (sd / np.sqrt(len(d))) if len(d) > 1 and sd > 0 else np.nan
                cells.append(f"{v:.{nd}f} ({d.mean() * k:+.{nd}f}, t={t:.1f})")
            lines.append(f"| {m} | {l:g} | {p:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("exp_dir")
    ap.add_argument("--probe", default=None)
    ap.add_argument("--reroute", nargs="*", default=[])
    ap.add_argument("--fig-dir", default="docs/figures/ga_ablation")
    a = ap.parse_args()
    exp, fig_dir = Path(a.exp_dir), Path(a.fig_dir)
    df = load_runs(exp)
    df.to_csv(exp / "ablation_runs.csv", index=False)
    cols = ["score", "score_eq", "all_loss", "all_qos", "loss_queue", "loss_noroute", "delay", "jitter", "hops",
            "energy_eff", "route_ms", "route_epoch_ms", "select_epoch_ms", "J_flow", "reroute", "gens_mean",
            "timed_out", "wall_s"]
    p = paired_vs_ref(df, cols)
    p.to_csv(exp / "ablation_summary.csv", index=False)
    md = ["# Ablation tầng GA — bảng tự sinh (analysis/ga_ablation.py)", "",
          chain_table(p, "score", "score = mất gói + vi phạm QoS (%)"),
          chain_table(p, "score_eq", "score_eq = vi phạm QoS + TB mất gói 3 dịch vụ (%)"),
          chain_table(p, "loss_queue", "mất gói do tràn hàng đợi (%)"),
          chain_table(p, "jitter", "jitter (ms)", 1, 2),
          chain_table(p, "reroute", "tỉ lệ luồng đổi đường ở đầu chu kỳ (%)", 100, 1)]
    for sc in scenarios_of(p):
        for l in sorted(p[p.scenario == sc].load.unique()):
            md.append(metrics_table(p, sc, l))
    md.append(timing_table(df))
    figs = [plot_chain(p, fig_dir), plot_chain(p, fig_dir, "score_eq", "score_eq (%)"),
            plot_chain(p, fig_dir, "jitter", "jitter (ms)", k=1),
            plot_chain(p, fig_dir, methods=HYBRID_PLOT, tag="hybrid"),
            plot_chain(p, fig_dir, "jitter", "jitter (ms)", k=1, methods=HYBRID_PLOT, tag="hybrid")]
    figs = [f for f in figs if f is not None]
    if a.probe and Path(a.probe).exists():
        rows, flows, hist = probe_frames(a.probe)
        md += [snapshot_table(rows), convergence_table(rows), correlation_table(flows, rows)]
        md.append(f"Lời giải GA của mô phỏng trùng GA-Fixed của probe ở {rows['main_matches_probe'].mean() * 100:.0f}% ảnh chụp. "
                  f"1-opt chạy tiếp từ GA-Fixed đổi TB {rows['ga_ls_moves'].mean():.0f} luồng/ảnh chụp "
                  f"({(rows['ga_ls_moves'] / rows['n_flows']).mean() * 100:.0f}% số luồng).\n")
        figs += [plot_convergence(hist, fig_dir), plot_snapshot_gap(rows, fig_dir)]
    if a.reroute:
        md.append(reroute_table(df, a.reroute))
    (exp / "ablation_tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"→ {exp / 'ablation_tables.md'}; hình: " + ", ".join(str(f) for f in figs))


if __name__ == "__main__":
    main()
