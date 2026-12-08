"""Hàng đợi mức luồng theo khe (không mô phỏng từng gói).

Mỗi cạnh có hướng e có hàng đợi Q_e (gói) ở nút phát. Trong một khe dài dt:
    vào  A_e = Σ gói của các luồng đi qua e trong khe
    ra   S_e = R_e·dt / L
    Q + A_e − S_e vượt Q_cap ⇒ phần dư bị rơi, chia cho các luồng theo tỉ lệ đóng góp vào A_e.

Gói rơi ở chặng trước KHÔNG đi tiếp: lượng vào chặng k+1 của một luồng = lượng vào chặng k
trừ phần rơi ở chặng k. Vì cạnh dùng chung giữa các luồng ở vị trí chặng khác nhau, tỉ lệ rơi
mỗi cạnh được tìm bằng lặp điểm bất động (`queue.loss_iterations` lần), rồi một lượt cuối
lan truyền xuôi với tỉ lệ rơi chốt lại ⇒ bảo toàn khối lượng chính xác theo từng luồng.

Độ trễ chặng: d/c + L/R + L·Q̄/R, với Q̄ = trung bình Q đầu và cuối khe.

Hàng đợi ưu tiên (bật khi truyền `queue_by_class` (n_eids, C) và `flow_class`):
    - mỗi cạnh có C lớp, lớp 0 cao nhất; dung lượng phục vụ S_e trong khe dành cho lớp 0 trước,
      phần còn lại cho lớp 1, rồi lớp 2... (ưu tiên chặt);
    - bộ đệm DÙNG CHUNG Q_cap cho mọi lớp; khi tổng phần còn lại sau phục vụ vượt Q_cap thì rơi
      gói MỚI ĐẾN của lớp thấp nhất trước (không đẩy gói đã nằm trong hàng đợi ra) ⇒ vẫn bảo toàn
      khối lượng theo từng luồng; luôn đủ gói mới đến để rơi vì Q_old ≤ Q_cap;
    - độ trễ hàng đợi của lớp c ≈ L·Q̄_{≤c}/R (chờ sau gói cùng lớp và lớp cao hơn);
    - khi mọi luồng cùng một lớp và các lớp khác rỗng, chạy đúng nhánh FIFO cũ trên cột lớp đó
      ⇒ trùng từng bit với FIFO.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from topology.common import SPEED_OF_LIGHT_M_S


@dataclass
class QueueStepResult:
    """Kết quả một khe. Mảng theo luồng có độ dài F (thứ tự `paths` truyền vào)."""
    delivered_pkts: np.ndarray     # (F,)
    lost_pkts: np.ndarray          # (F,) rơi do tràn hàng đợi
    delay_s: np.ndarray            # (F,) độ trễ đầu-cuối trong khe
    accepted_pkts_entry: np.ndarray  # (M,) gói được nhận vào hàng đợi ở mỗi (luồng, chặng)
    entry_flow: np.ndarray         # (M,) chỉ số luồng của mỗi phần tử
    entry_eid: np.ndarray          # (M,) eid của mỗi phần tử
    edge_offered_pkts: np.ndarray  # (n_eids,) tổng gói muốn vào mỗi cạnh (chưa trừ rơi trước đó)
    edge_overflow_pkts: np.ndarray  # (n_eids,)


def step_queues(queue_pkts: np.ndarray, queue_cap: float, rate_bps: np.ndarray,
                distance_m: np.ndarray, packet_bits: float, dt: float,
                paths: list[np.ndarray], offered_pkts: np.ndarray,
                iterations: int = 3, flow_class: np.ndarray | None = None,
                queue_by_class: np.ndarray | None = None) -> QueueStepResult:
    """Cập nhật `queue_pkts` (tổng) tại chỗ cho một khe và trả về mất gói / độ trễ theo luồng.

    Không có `queue_by_class` ⇒ FIFO (hành vi gốc). Có ⇒ hàng đợi ưu tiên chặt C lớp; khi đó
    `queue_by_class` cũng được cập nhật tại chỗ và `queue_pkts` = tổng theo lớp."""
    if queue_by_class is None:
        return _step_fifo(queue_pkts, queue_cap, rate_bps, distance_m, packet_bits, dt,
                          paths, offered_pkts, iterations)
    n_c = queue_by_class.shape[1]
    n_f = len(paths)
    cls = (np.zeros(n_f, dtype=np.int64) if flow_class is None
           else np.clip(np.asarray(flow_class, dtype=np.int64), 0, n_c - 1))
    used = np.unique(cls)
    if used.size <= 1:                                   # một lớp: đúng FIFO cũ trên cột đó
        k = int(used[0]) if used.size else 0
        others = np.delete(queue_by_class, k, axis=1)
        if not others.any():
            col = queue_by_class[:, k].copy()
            res = _step_fifo(col, queue_cap, rate_bps, distance_m, packet_bits, dt,
                             paths, offered_pkts, iterations)
            queue_by_class[:, k] = col
            queue_pkts[:] = col
            return res
    return _step_priority(queue_pkts, queue_by_class, queue_cap, rate_bps, distance_m,
                          packet_bits, dt, paths, offered_pkts, iterations, cls)


def _serve(backlog: np.ndarray, service: np.ndarray) -> np.ndarray:
    """Ưu tiên chặt: phần còn lại (n_e, C) sau khi phục vụ `service` (n_e,) từ lớp 0 trở xuống."""
    left = service.copy()
    remain = np.empty_like(backlog)
    for c in range(backlog.shape[1]):
        sc = np.minimum(backlog[:, c], left)
        remain[:, c] = backlog[:, c] - sc
        left = left - sc
    return remain


def _trim(remain: np.ndarray, cap: float, limit: np.ndarray | None = None) -> np.ndarray:
    """Lượng rơi (n_e, C) để tổng ≤ cap, lấy từ lớp thấp nhất trước; mỗi lớp rơi ≤ `limit`."""
    excess = np.maximum(0.0, remain.sum(axis=1) - cap)
    drop = np.zeros_like(remain)
    for c in range(remain.shape[1] - 1, -1, -1):
        avail = remain[:, c] if limit is None else np.minimum(remain[:, c], limit[:, c])
        d = np.minimum(avail, excess)
        drop[:, c] = d
        excess = excess - d
    return drop


def _step_priority(queue_pkts: np.ndarray, queue_by_class: np.ndarray, queue_cap: float,
                   rate_bps: np.ndarray, distance_m: np.ndarray, packet_bits: float, dt: float,
                   paths: list[np.ndarray], offered_pkts: np.ndarray, iterations: int,
                   cls: np.ndarray) -> QueueStepResult:
    """Hàng đợi ưu tiên chặt, bộ đệm dùng chung, rơi gói mới đến của lớp thấp trước."""
    n_e, n_c = queue_by_class.shape
    n_f = len(paths)
    service = rate_bps * dt / packet_bits
    q_old = queue_by_class.copy()

    if n_f == 0:
        q_new = _serve(q_old, service)
        queue_by_class[:] = q_new
        queue_pkts[:] = q_new.sum(axis=1)
        z = np.zeros(0)
        zi = np.zeros(0, dtype=np.int64)
        return QueueStepResult(z, z, z, z, zi, zi, np.zeros(n_e), np.zeros(n_e))

    lengths = np.array([len(p) for p in paths], dtype=np.int64)
    e = np.concatenate(paths).astype(np.int64)
    f_idx = np.repeat(np.arange(n_f), lengths)
    key = e * n_c + cls[f_idx]                           # chỉ số (cạnh, lớp) của mỗi (luồng, chặng)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    hop = np.arange(len(e)) - np.repeat(starts, lengths)
    max_hop = int(lengths.max())
    hop_pos = [np.flatnonzero(hop == k) for k in range(1, max_hop)]

    def drop_frac(inflow: np.ndarray) -> np.ndarray:
        a = np.bincount(key, weights=inflow, minlength=n_e * n_c).reshape(n_e, n_c)
        remain = _serve(q_old + a, service)
        drop = _trim(remain, queue_cap, limit=a)
        frac = np.divide(drop, a, out=np.zeros_like(a), where=a > 0)
        return np.minimum(frac, 1.0).ravel()

    def propagate(frac: np.ndarray) -> np.ndarray:
        inflow = offered_pkts[f_idx].astype(float)
        keep = 1.0 - frac[key]
        for pos in hop_pos:
            inflow[pos] = inflow[pos - 1] * keep[pos - 1]
        return inflow

    edge_offered = np.bincount(e, weights=offered_pkts[f_idx], minlength=n_e)
    inflow = offered_pkts[f_idx].astype(float)
    for _ in range(max(1, iterations)):
        frac = drop_frac(inflow)
        inflow = propagate(frac)
    frac = drop_frac(inflow)
    inflow = propagate(frac)

    loss_entry = inflow * frac[key]
    accepted = inflow - loss_entry
    acc = np.bincount(key, weights=accepted, minlength=n_e * n_c).reshape(n_e, n_c)
    q_new = _serve(q_old + acc, service)
    q_new = np.maximum(q_new - _trim(q_new, queue_cap), 0.0)    # sai số số học nhỏ khi tràn
    queue_by_class[:] = q_new
    queue_pkts[:] = q_new.sum(axis=1)

    last = starts + lengths - 1
    delivered = accepted[last]
    lost = offered_pkts - delivered

    q_avg_le = 0.5 * (np.cumsum(q_old, axis=1) + np.cumsum(q_new, axis=1))   # Q̄_{≤c}
    base = distance_m / SPEED_OF_LIGHT_M_S + packet_bits / rate_bps
    hop_delay = base[:, None] + packet_bits * q_avg_le / rate_bps[:, None]
    delay = np.bincount(f_idx, weights=hop_delay.ravel()[key], minlength=n_f)

    overflow = np.bincount(e, weights=loss_entry, minlength=n_e)
    return QueueStepResult(delivered, lost, delay, accepted, f_idx, e, edge_offered, overflow)


def _step_fifo(queue_pkts: np.ndarray, queue_cap: float, rate_bps: np.ndarray,
               distance_m: np.ndarray, packet_bits: float, dt: float,
               paths: list[np.ndarray], offered_pkts: np.ndarray,
               iterations: int = 3) -> QueueStepResult:
    """FIFO (mã gốc, không đổi): cập nhật `queue_pkts` tại chỗ."""
    n_e = len(queue_pkts)
    n_f = len(paths)
    service = rate_bps * dt / packet_bits
    q_old = queue_pkts.copy()

    if n_f == 0:
        queue_pkts[:] = np.maximum(0.0, q_old - service)
        z = np.zeros(0)
        zi = np.zeros(0, dtype=np.int64)
        return QueueStepResult(z, z, z, z, zi, zi, np.zeros(n_e), np.zeros(n_e))

    lengths = np.array([len(p) for p in paths], dtype=np.int64)
    e = np.concatenate(paths).astype(np.int64)
    f_idx = np.repeat(np.arange(n_f), lengths)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    hop = np.arange(len(e)) - np.repeat(starts, lengths)
    max_hop = int(lengths.max())
    hop_pos = [np.flatnonzero(hop == k) for k in range(1, max_hop)]

    def overflow_frac(inflow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.bincount(e, weights=inflow, minlength=n_e)
        over = np.maximum(0.0, q_old + a - service - queue_cap)
        frac = np.divide(over, a, out=np.zeros(n_e), where=a > 0)
        return np.minimum(frac, 1.0), a

    def propagate(frac: np.ndarray) -> np.ndarray:
        inflow = offered_pkts[f_idx].astype(float)
        keep = 1.0 - frac[e]
        for pos in hop_pos:
            inflow[pos] = inflow[pos - 1] * keep[pos - 1]
        return inflow

    edge_offered = np.bincount(e, weights=offered_pkts[f_idx], minlength=n_e)
    inflow = offered_pkts[f_idx].astype(float)
    for _ in range(max(1, iterations)):
        frac, _ = overflow_frac(inflow)
        inflow = propagate(frac)
    frac, _ = overflow_frac(inflow)
    inflow = propagate(frac)

    loss_entry = inflow * frac[e]
    accepted = inflow - loss_entry
    a_final = np.bincount(e, weights=inflow, minlength=n_e)
    acc_edge = a_final * (1.0 - frac)
    q_new = np.clip(q_old + acc_edge - service, 0.0, queue_cap)
    queue_pkts[:] = q_new

    last = starts + lengths - 1
    delivered = accepted[last]
    lost = offered_pkts - delivered

    q_avg = 0.5 * (q_old + q_new)
    hop_delay = (distance_m / SPEED_OF_LIGHT_M_S + packet_bits / rate_bps
                 + packet_bits * q_avg / rate_bps)
    delay = np.bincount(f_idx, weights=hop_delay[e], minlength=n_f)

    overflow = np.bincount(e, weights=loss_entry, minlength=n_e)
    return QueueStepResult(delivered, lost, delay, accepted, f_idx, e, edge_offered, overflow)
