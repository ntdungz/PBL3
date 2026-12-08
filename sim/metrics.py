"""Chỉ số QoS: tích lũy theo luồng, tổng hợp theo lần chạy / chu kỳ / loại dịch vụ.

- Độ trễ: trung bình có trọng số theo số gói giao thành công.
- Jitter: với mỗi luồng, độ lệch chuẩn (trọng số theo gói) của độ trễ theo khe; rồi trung bình
  qua các luồng có giao được gói.
- Mất gói: (rơi do tràn hàng đợi + không có đường) / tổng gói phát ra.
- Thông lượng: Mb giao thành công / thời gian. Hiệu quả năng lượng: Mb giao / J tiêu thụ
  (năng lượng phát của vệ tinh quy cho luồng theo lượng gói luồng đó được nhận ở mỗi chặng).
- Vi phạm QoS: luồng vi phạm nếu (có max_delay_ms và [không giao được gói hoặc độ trễ TB > ngưỡng])
  hoặc (có max_loss và tỉ lệ mất > ngưỡng). Dịch vụ không có ràng buộc thì không vi phạm.
- Theo lớp ưu tiên (khi queue.priority.n_classes > 1): mỗi luồng thuộc lớp mà nó ở nhiều khe nhất;
  summary["per_class"][str(c)] có cùng các chỉ số như "all".
"""
from __future__ import annotations

import numpy as np

from core.types import SERVICE_TYPES, Flow, ServiceMetrics

_FIELDS = ("offered", "delivered", "lost_queue", "lost_noroute", "w_delay", "w_delay_sq",
           "w_hops", "w_phd", "energy_j", "slots")


class _Acc:
    """Mảng tích lũy theo luồng."""

    def __init__(self, n: int) -> None:
        for f in _FIELDS:
            setattr(self, f, np.zeros(n))

    def reset(self) -> None:
        for f in _FIELDS:
            getattr(self, f).fill(0.0)


class MetricsCollector:
    def __init__(self, cfg: dict, flows: list[Flow]) -> None:
        self.cfg = cfg
        self.flows = flows
        self.n = len(flows)
        assert all(f.id == i for i, f in enumerate(flows)), "flow.id phải là 0..n-1"
        self.pkt_mb = float(cfg["links"]["packet_size_bits"]) / 1e6
        self.service = np.array([f.request.service for f in flows], dtype=object)
        services = cfg["traffic"]["services"]
        self.max_delay_ms = np.array([
            np.nan if (f.request.max_delay_ms if f.request.max_delay_ms is not None
                       else services[f.request.service].get("max_delay_ms")) is None
            else float(f.request.max_delay_ms if f.request.max_delay_ms is not None
                       else services[f.request.service]["max_delay_ms"])
            for f in flows])
        self.max_loss = np.array([
            float(services[f.request.service]["max_loss"])
            if services[f.request.service].get("max_loss") is not None else np.nan
            for f in flows])
        self.n_classes = max(1, int(((cfg["queue"].get("priority") or {}).get("n_classes")) or 1))
        self.class_slots = np.zeros((self.n, self.n_classes)) if self.n_classes > 1 else None
        self.run = _Acc(self.n)
        self.epoch = _Acc(self.n)
        self.epoch_start_t = 0.0

    # ------------------------------------------------------------------ ghi nhận

    def record_slot(self, flow_ids: np.ndarray, offered: np.ndarray, delivered: np.ndarray,
                    lost_queue: np.ndarray, lost_noroute: np.ndarray, delay_s: np.ndarray,
                    hops: np.ndarray, energy_j: np.ndarray, classes: np.ndarray | None = None) -> None:
        """Mọi mảng cùng độ dài với flow_ids (các luồng hoạt động trong khe).
        `classes`: lớp ưu tiên của từng luồng trong khe (None khi FIFO)."""
        if self.class_slots is not None and classes is not None and len(flow_ids):
            np.add.at(self.class_slots, (flow_ids, np.asarray(classes, dtype=np.int64)), 1.0)
        d = np.nan_to_num(delay_s, nan=0.0)
        h = np.maximum(hops, 1)
        for acc in (self.run, self.epoch):
            np.add.at(acc.offered, flow_ids, offered)
            np.add.at(acc.delivered, flow_ids, delivered)
            np.add.at(acc.lost_queue, flow_ids, lost_queue)
            np.add.at(acc.lost_noroute, flow_ids, lost_noroute)
            np.add.at(acc.w_delay, flow_ids, delivered * d)
            np.add.at(acc.w_delay_sq, flow_ids, delivered * d * d)
            np.add.at(acc.w_hops, flow_ids, delivered * hops)
            np.add.at(acc.w_phd, flow_ids, delivered * d / h)
            np.add.at(acc.energy_j, flow_ids, energy_j)
            np.add.at(acc.slots, flow_ids, 1.0)

    # ------------------------------------------------------------------ tổng hợp

    def _violations(self, acc: _Acc, idx: np.ndarray) -> np.ndarray:
        off, dl = acc.offered[idx], acc.delivered[idx]
        mean_delay_ms = np.divide(acc.w_delay[idx], dl, out=np.full(len(idx), np.inf), where=dl > 0) * 1e3
        loss = np.divide(off - dl, off, out=np.zeros(len(idx)), where=off > 0)
        md, ml = self.max_delay_ms[idx], self.max_loss[idx]
        v_delay = ~np.isnan(md) & (mean_delay_ms > np.nan_to_num(md, nan=np.inf))
        v_loss = ~np.isnan(ml) & (loss > np.nan_to_num(ml, nan=np.inf))
        return v_delay | v_loss

    def _group(self, acc: _Acc, idx: np.ndarray, duration_s: float) -> dict:
        idx = idx[acc.offered[idx] > 0]
        off = acc.offered[idx].sum()
        dl = acc.delivered[idx].sum()
        lost = acc.lost_queue[idx].sum() + acc.lost_noroute[idx].sum()
        energy = acc.energy_j[idx].sum()
        per_dl = acc.delivered[idx]
        has = per_dl > 0
        mean_f = np.divide(acc.w_delay[idx], per_dl, out=np.zeros(len(idx)), where=has)
        var_f = np.divide(acc.w_delay_sq[idx], per_dl, out=np.zeros(len(idx)), where=has) - mean_f ** 2
        jitter = np.sqrt(np.maximum(var_f[has], 0.0))
        return {
            "n_flows": int(len(idx)),
            "delay_ms": float(acc.w_delay[idx].sum() / dl * 1e3) if dl > 0 else 0.0,
            "per_hop_delay_ms": float(acc.w_phd[idx].sum() / dl * 1e3) if dl > 0 else 0.0,
            "jitter_ms": float(jitter.mean() * 1e3) if jitter.size else 0.0,
            "loss_rate": float(lost / off) if off > 0 else 0.0,
            "loss_rate_queue": float(acc.lost_queue[idx].sum() / off) if off > 0 else 0.0,
            "loss_rate_noroute": float(acc.lost_noroute[idx].sum() / off) if off > 0 else 0.0,
            "throughput_mbps": float(dl * self.pkt_mb / duration_s) if duration_s > 0 else 0.0,
            "offered_mbps": float(off * self.pkt_mb / duration_s) if duration_s > 0 else 0.0,
            "energy_j": float(energy),
            "energy_eff_mb_per_j": float(dl * self.pkt_mb / energy) if energy > 0 else 0.0,
            "avg_hops": float(acc.w_hops[idx].sum() / dl) if dl > 0 else 0.0,
            "qos_violation_rate": float(self._violations(acc, idx).mean()) if len(idx) else 0.0,
        }

    def summary(self, duration_s: float) -> dict:
        """Chỉ số cho cả lần chạy: {'all': {...}, 'per_service': {svc: {...}}}."""
        all_idx = np.arange(self.n)
        out = {
            "all": self._group(self.run, all_idx, duration_s),
            "per_service": {s: self._group(self.run, np.flatnonzero(self.service == s), duration_s)
                            for s in SERVICE_TYPES},
        }
        if self.class_slots is not None:
            major = np.argmax(self.class_slots, axis=1)
            out["per_class"] = {str(c): self._group(self.run, np.flatnonzero(major == c), duration_s)
                                for c in range(self.n_classes)}
        return out

    def epoch_metrics(self, t_end: float) -> dict[str, ServiceMetrics]:
        """ServiceMetrics theo loại dịch vụ cho chu kỳ vừa qua, rồi reset bộ đếm chu kỳ."""
        dur = t_end - self.epoch_start_t
        out: dict[str, ServiceMetrics] = {}
        for s in SERVICE_TYPES:
            g = self._group(self.epoch, np.flatnonzero(self.service == s), dur)
            out[s] = ServiceMetrics(
                n_flows=g["n_flows"], delay_ms=g["delay_ms"], per_hop_delay_ms=g["per_hop_delay_ms"],
                loss_rate=g["loss_rate"], throughput_mbps=g["throughput_mbps"],
                qos_violation_rate=g["qos_violation_rate"])
        self.epoch.reset()
        self.epoch_start_t = t_end
        return out

    def per_flow_table(self) -> list[dict]:
        """Kết quả từng luồng (để phân tích sau)."""
        acc = self.run
        rows = []
        for i, f in enumerate(self.flows):
            if acc.offered[i] <= 0:
                continue
            dl = acc.delivered[i]
            rows.append({
                "id": f.id, "src": f.request.src, "dst": f.request.dst,
                "service": f.request.service, "start_t": f.start_t, "rate_mbps": f.request.rate_mbps,
                "offered_mb": float(acc.offered[i] * self.pkt_mb),
                "delivered_mb": float(dl * self.pkt_mb),
                "loss_rate": float(1 - dl / acc.offered[i]),
                "delay_ms": float(acc.w_delay[i] / dl * 1e3) if dl > 0 else None,
                "avg_hops": float(acc.w_hops[i] / dl) if dl > 0 else None,
            })
        return rows
