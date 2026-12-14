"""Vẽ sơ đồ kiến trúc hai tầng CORE-LEO (LLM + RAG + GA) bằng matplotlib -> docs/figures/architecture.png."""
from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _box(ax, x: float, y: float, w: float, h: float, title: str, subtitle: str,
         fc: str, ec: str, title_color: str = "#111827", sub_color: str = "#374151", lw: float = 1.6):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    cx, cy = x + w / 2, y + h / 2
    if subtitle:
        ax.text(cx, cy + h * 0.19, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, cy - h * 0.18, subtitle, ha="center", va="center",
                fontsize=8.1, color=sub_color, linespacing=1.25, zorder=4)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=title_color, zorder=4)
    return patch


def _arrow(ax, start: tuple[float, float], end: tuple[float, float],
           label: str = "", color: str = "#374151", lw: float = 1.6,
           rad: float = 0.0, label_pos: tuple[float, float] | None = None):
    arr = FancyArrowPatch(
        start, end,
        arrowstyle="-|>,head_length=6,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx, my = label_pos if label_pos is not None else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.024)
        ax.text(mx, my, label, ha="center", va="center", fontsize=8.0,
                color=color, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92), zorder=6)


def draw(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(0.5, 0.962, "CORE-LEO Two-Level Architecture: LLM + RAG + Genetic Algorithm",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A")
    ax.text(0.5, 0.924, "Upper Level: Slow Weight & Priority Control (per epoch ΔT = 60 s)   |   Lower Level: Fast GA Routing & Sim (per slot Δt = 1 s)",
            ha="center", va="center", fontsize=9.5, color="#475569")

    # Upper container (Slow Control Plane)
    upper_bg = FancyBboxPatch((0.03, 0.45), 0.94, 0.435,
                              boxstyle="round,pad=0.012,rounding_size=0.02",
                              facecolor="#F0F6FF", edgecolor="#257DE0", linewidth=1.5, zorder=1)
    ax.add_patch(upper_bg)
    ax.text(0.05, 0.865, "UPPER LEVEL — Slow Control Plane (LLM + RAG + Reflection)",
            ha="left", va="center", fontsize=10, fontweight="bold", color="#1D4ED8", zorder=2)

    # Lower container (Fast Routing & Simulation Plane)
    lower_bg = FancyBboxPatch((0.03, 0.045), 0.94, 0.305,
                              boxstyle="round,pad=0.012,rounding_size=0.02",
                              facecolor="#F0FDF9", edgecolor="#009975", linewidth=1.5, zorder=1)
    ax.add_patch(lower_bg)
    ax.text(0.05, 0.33, "LOWER LEVEL — Fast Data & Optimization Plane (GA Router + LEO Simulator)",
            ha="left", va="center", fontsize=10, fontweight="bold", color="#047857", zorder=2)

    # Upper-level boxes
    _box(ax, 0.06, 0.59, 0.18, 0.16,
         "Telemetry & State",
         "queue_mean, n_hot_sats\nsunlit_ratio, low_bat_sats\ntraffic_mix (13-D)",
         fc="#FFFFFF", ec="#3B82F6")

    _box(ax, 0.295, 0.66, 0.205, 0.145,
         "RAG Knowledge Base",
         "StateVectorizer + FAISS / Qdrant\n48 multi-scenario cases\nTop-K cosine retrieval",
         fc="#DBEAFE", ec="#2563EB")

    _box(ax, 0.295, 0.485, 0.205, 0.115,
         "Reflection Memory",
         "Last 3 epochs KPI\n(delay, loss, qos_viol)",
         fc="#EFF6FF", ec="#60A5FA")

    _box(ax, 0.56, 0.59, 0.185, 0.185,
         "LLM Policy Agent",
         "OpenAI-compatible API\ncx/gpt-6-luna(high)\nJSON weight + prio reasoning",
         fc="#FEF3C7", ec="#D97706")

    _box(ax, 0.795, 0.59, 0.145, 0.185,
         "Guardrails",
         "Simplex [0.05, 0.90]\nsum = 1.0 per service\nFixedWeights fallback",
         fc="#FCE7F3", ec="#DB2777")

    # Lower-level boxes
    _box(ax, 0.06, 0.095, 0.23, 0.175,
         "Candidate Generator",
         "K = 5 penalty-Dijkstra paths\nper active (src, dst) flow\nLink-disjoint diversity",
         fc="#FFFFFF", ec="#10B981")

    _box(ax, 0.36, 0.095, 0.26, 0.175,
         "GA Scheduler (GARouter)",
         "Minimizes J = Σ(w_d·D + w_c·C + w_e·E)\n+ queue & battery penalties\nElitism + 1-opt / mutation",
         fc="#D1FAE5", ec="#059669")

    _box(ax, 0.69, 0.095, 0.25, 0.175,
         "LEO Network Simulator",
         "Telesat 351 sats | Eclipse shadow\nBattery hysteresis (0.15 / 0.25)\nMulti-class Priority Queue",
         fc="#ECFDF5", ec="#047857")

    # Upper-level arrows
    _arrow(ax, (0.24, 0.70), (0.295, 0.72), "13-D vec", color="#1D4ED8", label_pos=(0.267, 0.745))
    _arrow(ax, (0.50, 0.72), (0.56, 0.70), "Top-K", color="#1D4ED8", label_pos=(0.53, 0.745))
    _arrow(ax, (0.50, 0.545), (0.56, 0.625), "history", color="#2563EB", label_pos=(0.53, 0.565))
    # Direct state -> LLM curved cleanly ABOVE RAG Knowledge Base
    _arrow(ax, (0.15, 0.75), (0.64, 0.775), "state", color="#64748B", rad=-0.20, label_pos=(0.395, 0.835))
    _arrow(ax, (0.745, 0.682), (0.795, 0.682), "JSON", color="#B45309", label_pos=(0.77, 0.708))

    # Downlink arrows: Guardrails -> GA Scheduler & Sim Priority Queue
    _arrow(ax, (0.84, 0.59), (0.52, 0.27), "w_d, w_c, w_e", color="#BE185D", rad=-0.06, label_pos=(0.69, 0.415))
    _arrow(ax, (0.89, 0.59), (0.86, 0.27), "queue_priority", color="#BE185D", rad=-0.04, label_pos=(0.905, 0.415))

    # Lower-level arrows
    _arrow(ax, (0.29, 0.182), (0.36, 0.182), "K paths", color="#047857", label_pos=(0.325, 0.206))
    _arrow(ax, (0.62, 0.182), (0.69, 0.182), "flow routes", color="#047857", label_pos=(0.655, 0.206))

    # Feedback arrows routed cleanly in the inter-plane corridor (y ~ 0.39 - 0.42)
    _arrow(ax, (0.75, 0.27), (0.40, 0.485), "epoch metrics", color="#475569", rad=0.06, label_pos=(0.535, 0.395))
    _arrow(ax, (0.71, 0.27), (0.15, 0.59), "Telemetry feedback (per epoch ΔT)", color="#475569",
           rad=-0.10, label_pos=(0.24, 0.405))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "docs" / "figures" / "architecture.png"
    draw(out)
    print(f"Saved {out}")
