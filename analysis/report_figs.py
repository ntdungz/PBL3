"""Vẽ các hình kết quả của báo cáo (thông số công bố).

    .venv/bin/python -m analysis.report_figs --out "../report_ieee/Untitled Folder/figures" [--only network load svc traj timeline k]

Đọc results/pub_eval và results/pub_k_sweep. Mỗi hình một file PDF (hình mạng: PNG).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL, KDIR = ROOT / "results" / "pub_eval", ROOT / "results" / "pub_k_sweep"
METHODS = {"Min-delay": ("#247ae0", "o"), "DQ-Dijkstra": ("#e8622a", "s"), "GA-LLM-RAG": ("#00a884", "^")}
SCEN = {"pub_telesat": ("Telesat (351 vệ tinh)", (2, 3, 4)), "pub_starlink": ("Starlink (1584 vệ tinh)", (2, 3, 4, 12))}
SEEDS = (1, 2, 3)
KS = (1, 2, 3, 5, 7, 10)
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 9.5, "pdf.fonttype": 42, "lines.linewidth": 1.7, "mathtext.fontset": "stix"})


def runs(sc: str, m: str, load: int, root: Path = EVAL, seeds=SEEDS) -> list[dict]:
    return [json.loads((root / sc / m.replace(":", "_") / f"load{load}_seed{s}.json").read_text()) for s in seeds]


def ms(ds: list[dict], f) -> tuple[float, float]:
    x = [f(d) for d in ds]
    return float(np.mean(x)), float(np.std(x, ddof=1))


def vn(x: float, k: int = 1) -> str:
    return f"{x:.{k}f}".replace(".", ",")


def comma(ax) -> None:
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def by_load(out: Path, name: str, rows: list[tuple[str, object, float]]) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.7), sharex="col")
    for j, (sc, (title, loads)) in enumerate(SCEN.items()):
        for i, (yl, f, ymin) in enumerate(rows):
            ax, x = axs[i, j], np.array(loads)
            for m, (c, mk) in METHODS.items():
                y, e = zip(*(ms(runs(sc, m, l), f) for l in loads))
                ax.errorbar(x, y, e, color=c, marker=mk, ms=5.5, capsize=2.5, elinewidth=1, label=m)
            ax.set_xticks(x, [f"×{l}" for l in loads])
            ax.set_xlim(loads[0] - 0.08 * np.ptp(loads), loads[-1] + 0.08 * np.ptp(loads))
            if ymin is not None:
                ax.set_ylim(bottom=ymin)
            comma(ax)
            if i == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("Hệ số tải κ")
            if j == 0:
                ax.set_ylabel(yl)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / name)
    plt.close(fig)


def fig_load(out: Path) -> None:
    a = lambda k, s=1.0: lambda d: d["summary"]["all"][k] * s
    by_load(out, "loss_qos_vs_load.pdf", [("Mất gói (%)", a("loss_rate", 100), None),
                                         ("Vi phạm QoS (% luồng)", a("qos_violation_rate", 100), None)])
    by_load(out, "delay_thr_vs_load.pdf", [("Độ trễ TB (ms)", a("delay_ms"), None),
                                          ("Thông lượng (Gbps)", a("throughput_mbps", 1e-3), None)])


def fig_svc(out: Path) -> None:
    items = [("Mất gói\nnhạy BW", "bandwidth_sensitive", "loss_rate"), ("Vi phạm QoS\nnhạy BW", "bandwidth_sensitive", "qos_violation_rate"),
             ("Mất gói\nbest-effort", "best_effort", "loss_rate")]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, sc, load in zip(axs, SCEN, (3, 12)):
        for i, (m, (c, _)) in enumerate(METHODS.items()):
            y = [ms(runs(sc, m, load), lambda d: d["summary"]["per_service"][s][k] * 100)[0] for _, s, k in items]
            for b, v in zip(ax.bar(np.arange(3) + (i - 1) * 0.26, y, 0.24, color=c, label=m), y):
                ax.annotate(vn(v, 1 if v >= 0.95 else 2), (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(3), [t for t, *_ in items])
        ax.set_title(f"{SCEN[sc][0]}, κ = {load}")
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
        comma(ax)
    axs[0].set_ylabel("%")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out / "per_service.pdf")
    plt.close(fig)


def fig_traj(out: Path) -> None:
    h = runs("pub_telesat", "GA-LLM-RAG", 4, seeds=(1,))[0]["history"]
    parts = [("delay", "$w_d$ (trễ)", "#247ae0", "o"), ("congestion", "$w_c$ (nghẽn)", "#e8622a", "s")]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.3), sharey=True)
    for ax, (s, t) in zip(axs, (("delay_sensitive", "Nhạy trễ"), ("bandwidth_sensitive", "Nhạy băng thông"), ("best_effort", "Best-effort"))):
        for k, lb, c, mk in parts:
            ax.plot(range(1, len(h) + 1), [r["weights"][s][k] for r in h], color=c, marker=mk, ms=5, label=lb)
        ax.set_title(t)
        ax.set_xlabel("Chu kỳ n")
        ax.set_xticks(range(1, len(h) + 1))
        ax.set_ylim(0, 1)
        comma(ax)
    axs[0].set_ylabel("Trọng số")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "llm_weights_traj.pdf")
    plt.close(fig)


def fig_timeline(out: Path) -> None:
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 2.9), sharex=True)
    kern = np.ones(10) / 10
    for m, (c, _) in METHODS.items():
        ds = runs("pub_telesat", m, 3)
        for ax, key, s, smooth in zip(axs, ("loss_rate", "queue_mean"), (100, 1), (True, True)):
            y = np.mean([d["slot_log"][key] for d in ds], axis=0) * s
            if smooth:
                y = np.convolve(np.pad(y, (9, 0), mode="edge"), kern, mode="valid")
            ax.plot(np.arange(len(y)), y, color=c, lw=1.3, label=m)
    for ax, t in zip(axs, ("Mất gói (%)", "Hàng đợi TB\n(gói)")):
        ax.set_ylabel(t, fontsize=8)
        ax.tick_params(labelsize=8)
        for x in (60, 120, 180, 240):
            ax.axvline(x, color="#666", lw=0.7, ls=":")
        comma(ax)
    axs[1].set_xlabel("Thời gian mô phỏng (s)", fontsize=8.5)
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False, fontsize=7.5, handlelength=1.4, columnspacing=1)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.5)
    fig.savefig(out / "timeline_telesat_load3.pdf")
    plt.close(fig)


def k_runs(k: int, load: int) -> list[dict]:
    return runs("pub_telesat", "GA-W:default", load, KDIR / f"K{k:02d}", (11, 12, 13))


def k_time(k: int, load: int) -> list[dict]:
    """Đo tuần tự (chặng "timing"), không tranh CPU."""
    return runs("pub_telesat", "GA-W:default", load, KDIR.with_name("pub_k_sweep_timing") / f"K{k:02d}", (11,))


def k_table() -> None:
    sc = lambda d: 100 * (d["summary"]["all"]["loss_rate"] + d["summary"]["all"]["qos_violation_rate"])
    S = {k: np.array([sc(d) for l in (3, 4) for d in k_runs(k, l)]) for k in KS}
    T = {k: np.mean([d["summary"]["timing"]["route_epoch_mean_s"] for l in (3, 4) for d in k_time(k, l)]) for k in KS}
    G = {k: np.mean([d["ga"]["epoch_mean_select_s"] for l in (3, 4) for d in k_time(k, l)]) for k in KS}
    for k in KS:
        x = S[k] - S[5]
        print(f"K={k}: {S[k].mean():.2f} | {x.mean():+.2f} ± {x.std(ddof=1):.2f} | tốt hơn {(x < 0).sum()}/6 | {T[k] / T[5]:.2f}x "
              f"({T[k]:.2f} s, phần GA {G[k]:.2f} s)")


def fig_k(out: Path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
    a = lambda k: lambda d: d["summary"]["all"][k] * 100
    for ax, t, f in zip(axs, ("Mất gói (%)", "Vi phạm QoS (% luồng)", "Định tuyến đầu chu kỳ (s)"),
                        (a("loss_rate"), a("qos_violation_rate"), lambda d: d["summary"]["timing"]["route_epoch_mean_s"])):
        for load, c, mk in ((3, "#7a4fd0", "o"), (4, "#b8860b", "s")):
            if t.startswith("Định tuyến"):
                y, e = [f(k_time(k, load)[0]) for k in KS], None
            else:
                y, e = zip(*(ms(k_runs(k, load), f) for k in KS))
            ax.errorbar(KS, y, e, color=c, marker=mk, ms=5, capsize=2.5, elinewidth=1, label=f"κ = {load}")
        ax.axvline(5, color="#666", lw=0.8, ls="--")
        ax.set_xticks(KS)
        ax.set_title(t)
        ax.set_xlabel("Số ứng viên K")
        ax.set_ylim(bottom=0)
        comma(ax)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "k_sweep.pdf")
    plt.close(fig)


def fig_network(out: Path) -> None:
    from sim.config import deep_merge, load_config
    from topology import load_topology
    from topology.common import EARTH_RADIUS_M as R
    t = load_topology(deep_merge(load_config(ROOT / "configs/experiments/pub_telesat.yaml"), {"sim": {"duration_s": 300}}))
    lat, lon = np.radians(24), np.radians(122)
    n = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    e = np.array([-np.sin(lon), np.cos(lon), 0.0])
    P = np.stack([e, np.cross(n, e)], axis=1)
    sat = t.sat_pos_m[0]
    q, dep = sat @ P / R, sat @ n
    vis = (dep > 0) | (np.hypot(*q.T) > 1)                      # không bị Trái Đất che
    fig, ax = plt.subplots(figsize=(4.6, 5.0))
    ax.add_patch(plt.Circle((0, 0), 1, fc="#d6e6f5", ec="#8198ad", lw=1.2, zorder=0))
    g = np.radians(np.linspace(-180, 180, 361))
    lines = [(np.full_like(g, np.radians(a)), g) for a in range(-60, 61, 30)] + [(g / 2, np.full_like(g, np.radians(b))) for b in range(-180, 180, 30)]
    for la, lo in lines:
        x = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
        y = x @ P
        y[x @ n < 0] = np.nan
        ax.plot(*y.T, color="#b7cadb", lw=0.5, zorder=1)
    same = t.isl_pairs[:, 0] // t.sats_per_plane == t.isl_pairs[:, 1] // t.sats_per_plane
    for (a, b), s in zip(t.isl_pairs, same):
        if vis[a] and vis[b]:
            ax.plot(*q[[a, b]].T, color="#247ae0" if s else "#8a63d2", lw=0.9 if s else 0.6, zorder=2)
    ax.scatter(*q[vis].T, s=22, c="#f0a500", ec="white", lw=0.4, zorder=3)
    gs = t.gs_pos_m
    hot = [t.gs_names.index(c) for c in ("Tokyo", "Shanghai")]
    oth = [i for i in range(len(gs)) if gs[i] @ n > 0 and i not in hot]
    ax.scatter(*(gs[oth] @ P / R).T, marker="^", s=22, c="#1a8f3c", ec="white", lw=0.4, zorder=4)
    ax.scatter(*(gs[hot] @ P / R).T, marker="^", s=90, c="#c0392b", ec="white", lw=0.8, zorder=5)
    for i, name, d, ha in ((hot[0], "Tokyo", (0.05, 0.03), "left"), (hot[1], "Thượng Hải", (-0.05, 0.03), "right")):
        ax.text(*(gs[i] @ P / R + d), name, fontsize=10, ha=ha, zorder=6, bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
    from matplotlib.lines import Line2D as L
    ax.legend(handles=[L([], [], marker="o", ls="", c="#f0a500", label="Vệ tinh"), L([], [], c="#247ae0", label="ISL cùng mặt phẳng"),
                       L([], [], marker="^", ls="", ms=8, c="#c0392b", label="Trạm mặt đất điểm nóng"), L([], [], c="#8a63d2", label="ISL giữa hai mặt phẳng"),
                       L([], [], marker="^", ls="", c="#1a8f3c", label="Trạm mặt đất khác")],
              ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.02), frameon=False)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(out / "leo_network.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


FIGS = {"network": fig_network, "load": fig_load, "svc": fig_svc, "traj": fig_traj, "timeline": fig_timeline, "k": fig_k}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="+", choices=list(FIGS), default=list(FIGS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.only:
        FIGS[f](a.out)
    if "k" in a.only:
        k_table()


if __name__ == "__main__":
    main()
