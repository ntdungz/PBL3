"""summarize_state(net, t): vector tóm tắt ngắn gọn cho LLM / RAG.

Định nghĩa:
    queue_mean, queue_p90  trung bình / phân vị 90 của hàng đợi vệ tinh (gói), với hàng đợi
                           vệ tinh = tổng gói chờ trên mọi cạnh phát ra từ vệ tinh đó; chỉ xét
                           vệ tinh còn sống (Q̄, Q90 của STR-Agent)
    n_hot_sats             số vệ tinh có hàng đợi > queue.hot_queue_packets (N_hot)
    n_congested_links      số cạnh có hướng có Q/Q_cap ≥ queue.congestion_threshold (N_cong)
    n_low_battery_sats     số vệ tinh sống có SoC < energy.safe_soc
    n_failed_nodes         số nút (vệ tinh + trạm) đang hỏng (N_fail)
    load_ratio             trung bình (tải / tốc độ) của 10% cạnh hoạt động tải nặng nhất
                           (tải tính trước khi trừ gói rơi); > 1 là các cạnh nóng đang quá tải
    service_mix            tỉ lệ 3 loại dịch vụ trong các luồng đang hoạt động
    recent_loss_rate       tỉ lệ mất gói trong cửa sổ gần nhất (decision_epoch_s)
    recent_delay_ms        độ trễ đầu-cuối trung bình trong cửa sổ gần nhất
"""
from __future__ import annotations

import numpy as np

from core.types import SERVICE_TYPES

STATE_KEYS: tuple[str, ...] = (
    "queue_mean", "queue_p90", "n_hot_sats", "n_congested_links", "n_low_battery_sats",
    "n_failed_nodes", "load_ratio", "service_mix", "recent_loss_rate", "recent_delay_ms",
)


LOAD_TOP_FRACTION = 0.1


def sat_queues(net) -> np.ndarray:
    """Hàng đợi mỗi vệ tinh (N,) = tổng hàng đợi các cạnh đang hoạt động phát từ vệ tinh đó."""
    eids = net.active_eids()
    src = net.edge_src_sat[eids]
    m = src >= 0
    return np.bincount(src[m], weights=net.queue_pkts[eids][m], minlength=net.num_sats)


def summarize_state(net, t: float) -> dict:
    """Trả về dict chỉ chứa số (và dict số cho service_mix)."""
    cfg = net.cfg
    alive = net.alive_sats()
    sq = sat_queues(net)[alive]
    eids = net.active_eids()
    q = net.queue_pkts[eids]
    load = net.stats.edge_load_bps[eids]
    rate = net.rate_bps[eids]
    util = np.sort(load / rate)[::-1]
    top = util[: max(1, int(np.ceil(LOAD_TOP_FRACTION * util.size)))] if util.size else util
    soc = net.battery_j / net.battery_cap_j

    counts = net.stats.service_counts or {}
    total = sum(counts.values())
    mix = {s: round(counts.get(s, 0) / total, 3) if total else 0.0 for s in SERVICE_TYPES}

    return {
        "queue_mean": round(float(sq.mean()) if sq.size else 0.0, 3),
        "queue_p90": round(float(np.percentile(sq, 90)) if sq.size else 0.0, 3),
        "n_hot_sats": int((sq > float(cfg["queue"]["hot_queue_packets"])).sum()),
        "n_congested_links": int((q / net.queue_cap_pkts >= float(cfg["queue"]["congestion_threshold"])).sum()),
        "n_low_battery_sats": int(((soc < float(cfg["energy"]["safe_soc"])) & alive).sum()),
        "n_failed_nodes": len(net.failed_nodes),
        "load_ratio": round(float(top.mean()) if top.size else 0.0, 4),
        "service_mix": mix,
        "recent_loss_rate": round(float(net.stats.recent_loss_rate), 4),
        "recent_delay_ms": round(float(net.stats.recent_delay_ms), 3),
    }
