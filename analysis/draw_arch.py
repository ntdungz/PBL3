"""Vẽ sơ đồ kiến trúc hai tầng CORE-LEO -> docs/figures/core_leo_architecture.png.

    python -m analysis.draw_arch [--lang en|vi] [--out PATH]

Tọa độ tính bằng inch trên khung W x H, nên sửa vị trí khối ở draw() là thấy ngay tỉ lệ thật.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

W, H = 10.4, 6.5
INK, MUTED, SHADE = "#1a1a1a", "#555555", "#ededed"
FONT = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}

LABELS_EN: dict[str, str] = {
    "upper": "Slow loop: weight policy, once per epoch (ΔT = 60 s)",
    "lower": "Fast loop: routing and simulation, slot Δt = 1 s",
    "tel_t": "Network state",
    "tel_s": "queues, congested links,\nbattery, failures, load,\nloss, delay, service mix",
    "rag_t": "Knowledge base",
    "rag_s": "48 past cases (state, best weights)\ntop-3 by cosine similarity",
    "ref_t": "Reflection",
    "ref_s": "weights and per-service KPIs\nof the last 3 epochs",
    "llm_t": "LLM policy",
    "llm_s": "picks weights for\neach service class\n\ncalled only when the\nstate is anomalous",
    "grd_t": "Guardrails",
    "grd_s": "each $w$ in [0.05, 0.90]\n$w_d + w_c + w_e = 1$\n\non error: use\ndefault weights",
    "sim_t": "LEO network simulator",
    "sim_s": "3-class priority queues, shutdown on low battery",
    "sun": "sunlit", "dark": "eclipse",
    "cand_t": "Candidate paths",
    "cand_s": "$K = 5$ per flow\nYen, congestion-avoiding,\nnoisy re-weighting",
    "ga_t": "Genetic algorithm",
    "ga_s": "one path per flow, minimizing\n$\\Sigma\\,(w_d D + w_c C + w_e E)$\n+ penalties",
    "a_vec": "12-D vector", "a_topk": "similar cases", "a_hist": "history", "a_state": "current state",
    "a_w": "$w_d,\\ w_c,\\ w_e$", "a_net": "topology,\nflows", "a_kp": "paths", "a_routes": "selected routes",
    "a_metrics": "epoch KPIs", "a_fb": "telemetry",
}

LABELS_VI: dict[str, str] = {
    "upper": "Vòng chậm: chọn trọng số, mỗi chu kỳ một lần (ΔT = 60 s)",
    "lower": "Vòng nhanh: định tuyến và mô phỏng, khe Δt = 1 s",
    "tel_t": "Trạng thái mạng",
    "tel_s": "hàng đợi, liên kết nghẽn,\npin, sự cố, tải, mất gói,\ntrễ, tỉ lệ dịch vụ",
    "rag_t": "Kho tri thức",
    "rag_s": "48 ca (trạng thái, trọng số tốt nhất)\ntop-3 theo độ tương đồng cosine",
    "ref_t": "Reflection",
    "ref_s": "trọng số và KPI theo dịch vụ\ncủa 3 chu kỳ gần nhất",
    "llm_t": "LLM",
    "llm_s": "chọn trọng số cho\ntừng loại dịch vụ\n\nchỉ gọi khi trạng thái\nbất thường",
    "grd_t": "Rào chắn",
    "grd_s": "mỗi $w$ trong [0.05, 0.90]\n$w_d + w_c + w_e = 1$\n\nkhi lỗi: dùng\ntrọng số mặc định",
    "sim_t": "Bộ mô phỏng mạng LEO",
    "sim_s": "hàng đợi ưu tiên 3 lớp, ngắt vệ tinh khi cạn pin",
    "sun": "vùng sáng", "dark": "vùng tối",
    "cand_t": "Đường ứng viên",
    "cand_s": "$K = 5$ mỗi luồng\nYen, né nghẽn,\nnhiễu trọng số cạnh",
    "ga_t": "Giải thuật di truyền",
    "ga_s": "một đường mỗi luồng, cực tiểu\n$\\Sigma\\,(w_d D + w_c C + w_e E)$\n+ các khoản phạt",
    "a_vec": "vector 12 chiều", "a_topk": "ca tương tự", "a_hist": "lịch sử", "a_state": "trạng thái hiện tại",
    "a_w": "$w_d,\\ w_c,\\ w_e$", "a_net": "topo,\nluồng", "a_kp": "đường", "a_routes": "đường được chọn",
    "a_metrics": "KPI chu kỳ", "a_fb": "telemetry",
}


def _box(ax, x: float, y: float, w: float, h: float, title: str, body: str, fc: str = "white") -> None:
    """Khối chữ nhật: tên khối ở trên, gạch mảnh, mô tả bên dưới."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=INK, linewidth=0.9, zorder=3))
    ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=INK, zorder=4)
    ax.plot([x, x + w], [y + h - 0.33] * 2, color=INK, lw=0.5, zorder=4)
    ax.text(x + w / 2, y + (h - 0.33) / 2, body, ha="center", va="center", fontsize=9.6,
            color=INK, linespacing=1.2, zorder=4)


def _plane(ax, x: float, y: float, w: float, h: float, label: str, label_x: float) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=MUTED, linewidth=0.8,
                           linestyle=(0, (5, 3)), zorder=1))
    ax.text(label_x, y + h - 0.17, label, ha="left", va="center", fontsize=10.5, style="italic", color=INK)


def _arrow(ax, pts: list[tuple[float, float]], label: str = "", at: tuple[float, float] = (0, 0),
           ha: str = "center") -> None:
    """Mũi tên gấp khúc qua các điểm pts; nhãn đặt cạnh đường, không đè lên đường."""
    if len(pts) > 2:
        ax.plot(*zip(*pts[:-1]), color=INK, lw=1.0, solid_joinstyle="miter", solid_capstyle="butt", zorder=2)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=5,
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.2", color=INK, lw=1.0,
                                shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, ha=ha, va="center", fontsize=9.2, color=INK, linespacing=1.05, zorder=6)


def _constellation(ax, x: float, y: float, w: float, h: float, L: dict[str, str]) -> None:
    """Lưới +Grid 3 x 6 vệ tinh, một phần trong vùng tối, một tuyến GS-GS được tô đậm."""
    dark_x = x + 0.66 * w
    ax.add_patch(Rectangle((dark_x, y), x + w - dark_x, h, facecolor="#d6d6d6", edgecolor="none", zorder=3.1))
    ax.text(x + 0.06, y + h - 0.11, L["sun"], fontsize=8.6, style="italic", va="center", color=MUTED, zorder=5)
    ax.text(x + w - 0.06, y + h - 0.11, L["dark"], fontsize=8.6, style="italic", va="center", ha="right",
            color=MUTED, zorder=5)
    dx, dy, skew = (w - 0.62) / 5, 0.29, 0.10
    pos = {(r, c): (x + 0.2 + c * dx + r * skew, y + 0.42 + r * dy) for r in range(3) for c in range(6)}
    off = {(1, 4)}                                     # vệ tinh ngắt vì cạn pin
    for (r, c), p in pos.items():
        for q in ((r, c + 1), (r + 1, c)):
            if q in pos and not off & {(r, c), q}:
                ax.plot(*zip(p, pos[q]), color="#8a8a8a", lw=0.6, zorder=3.5)
    gs = [(pos[0, 0][0] + 0.12, y + 0.1), (pos[0, 5][0] - 0.12, y + 0.1)]
    route = [gs[0], pos[0, 0], pos[1, 0], pos[1, 1], pos[1, 2], pos[1, 3], pos[0, 3], pos[0, 4], pos[0, 5], gs[1]]
    ax.plot(*zip(*route), color=INK, lw=1.9, solid_joinstyle="round", zorder=3.6)
    for k, p in pos.items():
        ax.add_patch(Circle(p, 0.047, facecolor="white" if k in off else INK, edgecolor=INK, lw=0.9, zorder=4))
    for gx, gy in gs:
        ax.add_patch(Polygon([(gx - 0.08, gy - 0.05), (gx + 0.08, gy - 0.05), (gx, gy + 0.09)],
                             facecolor="white", edgecolor=INK, lw=0.9, zorder=4))


def draw(out_path: Path, labels: dict[str, str] = LABELS_EN) -> None:
    L = labels
    with plt.rc_context(FONT):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, W), ylim=(0, H))
        ax.axis("off")

        _plane(ax, 0.15, 3.3, 10.1, 3.05, L["upper"], label_x=0.27)
        _plane(ax, 0.15, 0.15, 10.1, 2.65, L["lower"], label_x=5.3)   # tránh hai mũi tên phản hồi bên trái

        # Vòng chậm
        _box(ax, 0.4, 4.25, 1.75, 1.05, L["tel_t"], L["tel_s"])
        _box(ax, 3.1, 5.15, 2.35, 0.8, L["rag_t"], L["rag_s"])
        _box(ax, 3.1, 3.55, 2.35, 0.8, L["ref_t"], L["ref_s"])
        _box(ax, 6.4, 3.55, 1.5, 2.4, L["llm_t"], L["llm_s"], fc=SHADE)
        _box(ax, 8.35, 3.95, 1.7, 1.6, L["grd_t"], L["grd_s"])

        _arrow(ax, [(1.275, 5.3), (1.275, 5.55), (3.1, 5.55)], L["a_vec"], (2.2, 5.66))
        _arrow(ax, [(2.15, 4.75), (6.4, 4.75)], L["a_state"], (4.275, 4.87))
        _arrow(ax, [(5.45, 5.55), (6.4, 5.55)], L["a_topk"], (5.92, 5.66))
        _arrow(ax, [(5.45, 3.95), (6.4, 3.95)], L["a_hist"], (5.92, 4.06))
        _arrow(ax, [(7.9, 4.75), (8.35, 4.75)])

        # Vòng nhanh
        sx, sy, sw, sh = 0.4, 0.35, 4.1, 2.0
        ax.add_patch(Rectangle((sx, sy), sw, sh, facecolor="white", edgecolor=INK, linewidth=0.9, zorder=3))
        ax.text(sx + sw / 2, sy + sh - 0.17, L["sim_t"], ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=INK, zorder=4)
        ax.plot([sx, sx + sw], [sy + sh - 0.33] * 2, color=INK, lw=0.5, zorder=4)
        _constellation(ax, sx + 0.12, sy + 0.32, sw - 0.24, 1.27, L)
        ax.text(sx + sw / 2, sy + 0.16, L["sim_s"], ha="center", va="center", fontsize=9.6, color=INK, zorder=4)

        _box(ax, 5.3, 1.15, 1.75, 1.1, L["cand_t"], L["cand_s"])
        _box(ax, 7.85, 1.15, 2.2, 1.1, L["ga_t"], L["ga_s"], fc=SHADE)

        _arrow(ax, [(4.5, 1.7), (5.3, 1.7)], L["a_net"], (4.9, 1.92))
        _arrow(ax, [(7.05, 1.7), (7.85, 1.7)], L["a_kp"], (7.42, 1.81))
        _arrow(ax, [(8.95, 1.15), (8.95, 0.65), (4.5, 0.65)], L["a_routes"], (6.7, 0.77))

        # Liên kết hai vòng
        _arrow(ax, [(9.2, 3.95), (9.2, 2.25)], L["a_w"], (9.3, 3.05), ha="left")
        _arrow(ax, [(1.275, 2.35), (1.275, 4.25)], L["a_fb"], (1.375, 3.05), ha="left")
        _arrow(ax, [(3.8, 2.35), (3.8, 3.55)], L["a_metrics"], (3.9, 3.05), ha="left")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=220, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Vẽ sơ đồ kiến trúc CORE-LEO")
    ap.add_argument("--lang", choices=("en", "vi"), default="en")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent.parent / "docs" / "figures" / "core_leo_architecture.png")
    a = ap.parse_args()
    draw(a.out, LABELS_VI if a.lang == "vi" else LABELS_EN)
    print(f"Saved {a.out}")
