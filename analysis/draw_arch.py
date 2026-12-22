"""Vẽ sơ đồ kiến trúc hai tầng CORE-LEO (LLM + RAG + GA) bằng matplotlib -> docs/figures/architecture.png."""
from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


LABELS_EN: dict[str, str] = {
    "title": "CORE-LEO Two-Level Architecture: LLM + RAG + Genetic Algorithm",
    "subtitle": "Upper Level: Slow Weight Control (per epoch ΔT = 60 s)   |   Lower Level: GA Routing & Sim (per slot Δt = 1 s)",
    "upper": "UPPER LEVEL — Slow Control Plane (LLM + RAG + Reflection)",
    "lower": "LOWER LEVEL — Fast Plane (GA + LEO Simulator)",
    "tel_t": "Telemetry & State",
    "tel_s": "queue_mean/p90, n_hot_sats\nn_congested_links, n_low_battery\nload, loss, delay, mix (12-D)",
    "rag_t": "RAG Knowledge Base",
    "rag_s": "z-score + L2 StateVectorizer\nFAISS IndexFlatIP, 48 cases\nTop-3 cosine retrieval",
    "ref_t": "Reflection Memory",
    "ref_s": "Last 3 epochs: weights +\nper-service KPI (delay, loss, QoS)",
    "llm_t": "LLM Policy Agent",
    "llm_s": "OpenAI-compatible API\ncx/gpt-6-luna(high)\nJSON: rationale + weights",
    "grd_t": "Guardrails",
    "grd_s": "Project to simplex\n[0.05, 0.90], sum = 1\nFallback: default weights",
    "cand_t": "Candidate Generator",
    "cand_s": "K = 5 paths per flow:\nYen KSP + congestion-avoid\n+ noisy re-weighting",
    "ga_t": "GA Scheduler (GARouter)",
    "ga_s": "Minimizes J = Σ(w_d·D + w_c·C + w_e·E)\n+ QoS, overflow & battery penalties\nTournament, uniform crossover, elitism",
    "sim_t": "LEO Network Simulator",
    "sim_s": "Telesat 351 sats | Eclipse shadow\nBattery hysteresis (0.15 / 0.25)\n3-class Priority Queue",
    "a_vec": "12-D vec", "a_topk": "Top-K", "a_hist": "history", "a_state": "state", "a_json": "JSON",
    "a_w": "w_d, w_c, w_e", "a_kp": "K paths", "a_routes": "flow routes",
    "a_metrics": "epoch metrics", "a_fb": "Telemetry feedback (per epoch ΔT)",
}

LABELS_VI: dict[str, str] = {
    "title": "Kiến trúc hai tầng: LLM + RAG + Giải thuật Di truyền",
    "subtitle": "Tầng trên: điều chỉnh trọng số (mỗi chu kỳ ΔT = 60 s)   |   Tầng dưới: định tuyến GA và mô phỏng (mỗi khe Δt = 1 s)",
    "upper": "TẦNG TRÊN — Mặt phẳng điều khiển chậm (LLM + RAG + Reflection)",
    "lower": "TẦNG DƯỚI — Tối ưu nhanh (GA + mô phỏng LEO)",
    "tel_t": "Telemetry và trạng thái",
    "tel_s": "queue_mean/p90, n_hot_sats\nn_congested_links, n_low_battery\ntải, mất gói, trễ, mix (12 chiều)",
    "rag_t": "Kho tri thức RAG",
    "rag_s": "Chuẩn hóa z-score + L2\nFAISS IndexFlatIP, 48 bản ghi\nTruy xuất top-3 theo cosine",
    "ref_t": "Bộ nhớ Reflection",
    "ref_s": "3 chu kỳ gần nhất: trọng số +\nKPI theo dịch vụ (trễ, mất gói, QoS)",
    "llm_t": "Tác tử LLM",
    "llm_s": "API tương thích OpenAI\ncx/gpt-6-luna(high)\nJSON: lý giải + trọng số",
    "grd_t": "Rào chắn",
    "grd_s": "Chiếu lên đơn hình\n[0.05, 0.90], tổng = 1\nLỗi → trọng số mặc định",
    "cand_t": "Sinh đường ứng viên",
    "cand_s": "K = 5 đường mỗi luồng:\nYen + né nghẽn\n+ nhiễu trọng số cạnh",
    "ga_t": "Bộ lập lịch GA",
    "ga_s": "Cực tiểu J = Σ(w_d·D + w_c·C + w_e·E)\n+ phạt QoS, tràn hàng đợi, pin\nGiải đấu, lai đồng đều, giữ ưu tú",
    "sim_t": "Bộ mô phỏng mạng LEO",
    "sim_s": "Telesat 351 vệ tinh | Vùng tối\nNgắt/hồi phục pin (0.15 / 0.25)\nHàng đợi ưu tiên 3 lớp",
    "a_vec": "12 chiều", "a_topk": "Top-K", "a_hist": "lịch sử", "a_state": "trạng thái", "a_json": "JSON",
    "a_w": "w_d, w_c, w_e", "a_kp": "K đường", "a_routes": "đường của luồng",
    "a_metrics": "KPI chu kỳ", "a_fb": "Phản hồi telemetry (mỗi chu kỳ ΔT)",
}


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


def draw(out_path: Path, labels: dict[str, str] = LABELS_EN) -> None:
    L = labels
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title
    ax.text(0.5, 0.962, L["title"],
            ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A")
    ax.text(0.5, 0.924, L["subtitle"],
            ha="center", va="center", fontsize=9.5, color="#475569")

    # Upper container (Slow Control Plane)
    upper_bg = FancyBboxPatch((0.03, 0.45), 0.94, 0.435,
                              boxstyle="round,pad=0.012,rounding_size=0.02",
                              facecolor="#F0F6FF", edgecolor="#257DE0", linewidth=1.5, zorder=1)
    ax.add_patch(upper_bg)
    ax.text(0.05, 0.865, L["upper"],
            ha="left", va="center", fontsize=10, fontweight="bold", color="#1D4ED8", zorder=2)

    # Lower container (Fast Routing & Simulation Plane)
    lower_bg = FancyBboxPatch((0.03, 0.045), 0.94, 0.305,
                              boxstyle="round,pad=0.012,rounding_size=0.02",
                              facecolor="#F0FDF9", edgecolor="#009975", linewidth=1.5, zorder=1)
    ax.add_patch(lower_bg)
    ax.text(0.05, 0.33, L["lower"],
            ha="left", va="center", fontsize=10, fontweight="bold", color="#047857", zorder=2)

    # Upper-level boxes
    _box(ax, 0.06, 0.59, 0.18, 0.16,
         L["tel_t"], L["tel_s"],
         fc="#FFFFFF", ec="#3B82F6")

    _box(ax, 0.295, 0.66, 0.205, 0.145,
         L["rag_t"], L["rag_s"],
         fc="#DBEAFE", ec="#2563EB")

    _box(ax, 0.295, 0.485, 0.205, 0.115,
         L["ref_t"], L["ref_s"],
         fc="#EFF6FF", ec="#60A5FA")

    _box(ax, 0.56, 0.59, 0.185, 0.185,
         L["llm_t"], L["llm_s"],
         fc="#FEF3C7", ec="#D97706")

    _box(ax, 0.795, 0.59, 0.145, 0.185,
         L["grd_t"], L["grd_s"],
         fc="#FCE7F3", ec="#DB2777")

    # Lower-level boxes
    _box(ax, 0.06, 0.095, 0.23, 0.175,
         L["cand_t"], L["cand_s"],
         fc="#FFFFFF", ec="#10B981")

    _box(ax, 0.36, 0.095, 0.26, 0.175,
         L["ga_t"], L["ga_s"],
         fc="#D1FAE5", ec="#059669")

    _box(ax, 0.69, 0.095, 0.25, 0.175,
         L["sim_t"], L["sim_s"],
         fc="#ECFDF5", ec="#047857")

    # Upper-level arrows
    _arrow(ax, (0.24, 0.70), (0.295, 0.72), L["a_vec"], color="#1D4ED8", label_pos=(0.267, 0.745))
    _arrow(ax, (0.50, 0.72), (0.56, 0.70), L["a_topk"], color="#1D4ED8", label_pos=(0.53, 0.745))
    _arrow(ax, (0.50, 0.545), (0.56, 0.625), L["a_hist"], color="#2563EB", label_pos=(0.53, 0.565))
    # Direct state -> LLM curved cleanly ABOVE RAG Knowledge Base
    _arrow(ax, (0.15, 0.75), (0.64, 0.775), L["a_state"], color="#64748B", rad=-0.20, label_pos=(0.395, 0.835))
    _arrow(ax, (0.745, 0.682), (0.795, 0.682), L["a_json"], color="#B45309", label_pos=(0.77, 0.708))

    # Downlink arrow: Guardrails -> GA Scheduler
    _arrow(ax, (0.84, 0.59), (0.52, 0.27), L["a_w"], color="#BE185D", rad=-0.06, label_pos=(0.69, 0.415))

    # Lower-level arrows
    _arrow(ax, (0.29, 0.182), (0.36, 0.182), L["a_kp"], color="#047857", label_pos=(0.325, 0.206))
    _arrow(ax, (0.62, 0.182), (0.69, 0.182), L["a_routes"], color="#047857", label_pos=(0.655, 0.206))

    # Feedback arrows routed cleanly in the inter-plane corridor (y ~ 0.39 - 0.42)
    _arrow(ax, (0.75, 0.27), (0.40, 0.485), L["a_metrics"], color="#475569", rad=0.06, label_pos=(0.535, 0.395))
    _arrow(ax, (0.71, 0.27), (0.15, 0.59), L["a_fb"], color="#475569",
           rad=-0.10, label_pos=(0.24, 0.405))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "docs" / "figures" / "architecture.png"
    draw(out)
    print(f"Saved {out}")
