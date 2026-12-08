"""Mô hình tải liên kết dùng chung cho fitness của GA và cho đánh giá ước lượng (bench).

Với một cạnh u->v có tải λ (bps) = background_load_bps + tổng tốc độ các luồng chọn cạnh:
    ρ      = λ / R                                   mức sử dụng
    Q_est  = min(Q_cap, Q0 + ρ²/(1-ρ))   nếu ρ < 1   (Q0 hiện tại + hàng đợi M/M/1)
           = Q_cap                       nếu ρ ≥ 1   (hàng đợi sẽ đầy)
    tràn   = (Q0 + ρ²/(1-ρ) ≥ Q_cap) hoặc ρ ≥ 1
    trễ    = d/c + L/R + L·Q_est/R
    nghẽn  = max(ρ, Q_est/Q_cap)

Các hàm nhận numpy array hoặc số, để GA vector hóa và bench dùng chung một công thức.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.types import SERVICE_TYPES, Flow, NetworkView
from routing.base import packet_bits, path_edges

_EPS = 1e-12


def queue_estimate(rho: np.ndarray, q0: np.ndarray, cap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (Q_est đã kẹp ở Q_cap, cờ tràn hàng đợi)."""
    rho = np.asarray(rho, dtype=float)
    safe = np.minimum(rho, 1.0 - 1e-9)
    mm1 = np.where(rho < 1.0, safe * safe / np.maximum(1.0 - safe, _EPS), np.inf)
    q = np.asarray(q0, dtype=float) + mm1
    overflow = (q >= cap) | (rho >= 1.0)
    return np.minimum(q, cap), overflow


def link_metrics(load_bps: np.ndarray, rate_bps: np.ndarray, q0: np.ndarray, cap: np.ndarray,
                 prop_s: np.ndarray, L: float) -> dict[str, np.ndarray]:
    """Mức sử dụng, hàng đợi ước lượng, trễ một chặng (s), mức nghẽn, cờ tràn của từng cạnh."""
    rho = np.asarray(load_bps, dtype=float) / rate_bps
    q, overflow = queue_estimate(rho, q0, cap)
    delay = prop_s + L / rate_bps + L * q / rate_bps
    cong = np.maximum(rho, q / cap)
    return {"rho": rho, "queue": q, "delay_s": delay, "cong": cong, "overflow": overflow}


@dataclass
class RoutesEval:
    """Kết quả đánh giá ước lượng một bộ đường (không phải mô phỏng gói tin)."""
    delay_ms: dict[int, float]
    hops: dict[int, int]
    max_util: float                     # max ρ trên các cạnh có luồng đi qua
    mean_delay_ms: float
    mean_hops: float
    n_overflow_edges: int               # số cạnh được dùng có nguy cơ tràn hàng đợi
    qos_violation_rate: float           # tỉ lệ luồng có max_delay_ms bị vượt
    per_service: dict[str, dict[str, float]] = field(default_factory=dict)


def evaluate_routes(net: NetworkView, flows: list[Flow], routes: dict[int, list[str]]) -> RoutesEval:
    """Đánh giá các đường bằng cùng mô hình tải với fitness của GA: tải trên mỗi cạnh =
    background_load_bps + tổng tốc độ các luồng (trong `routes`) đi qua cạnh đó."""
    g = net.graph
    L = packet_bits(net.cfg)
    load: dict[tuple[str, str], float] = {}
    by_id = {f.id: f for f in flows}
    for fid, path in routes.items():
        r = by_id[fid].request.rate_mbps * 1e6
        for e in path_edges(path):
            load[e] = load.get(e, 0.0) + r
    edges = list(load)
    if not edges:
        return RoutesEval({}, {}, 0.0, float("nan"), float("nan"), 0, 0.0, {})
    attrs = [g.edges[e] for e in edges]
    m = link_metrics(
        np.array([load[e] + a["background_load_bps"] for e, a in zip(edges, attrs)]),
        np.array([a["rate_bps"] for a in attrs]),
        np.array([a["queue_pkts"] for a in attrs]),
        np.array([a["queue_cap_pkts"] for a in attrs]),
        np.array([a["prop_delay_s"] for a in attrs]),
        L,
    )
    idx = {e: i for i, e in enumerate(edges)}
    delay_ms: dict[int, float] = {}
    hops: dict[int, int] = {}
    n_viol = n_with_bound = 0
    per: dict[str, list[tuple[float, int]]] = {s: [] for s in SERVICE_TYPES}
    for fid, path in routes.items():
        d = float(sum(m["delay_s"][idx[e]] for e in path_edges(path))) * 1e3
        delay_ms[fid] = d
        hops[fid] = len(path) - 1
        req = by_id[fid].request
        per[req.service].append((d, len(path) - 1))
        bound = max_delay_ms_of(req, net.cfg)
        if bound is not None:
            n_with_bound += 1
            n_viol += d > bound
    per_service = {
        s: {"n_flows": len(v),
            "delay_ms": float(np.mean([x[0] for x in v])),
            "per_hop_delay_ms": float(np.mean([x[0] / max(x[1], 1) for x in v]))}
        for s, v in per.items() if v
    }
    return RoutesEval(
        delay_ms=delay_ms, hops=hops,
        max_util=float(m["rho"].max()),
        mean_delay_ms=float(np.mean(list(delay_ms.values()))),
        mean_hops=float(np.mean(list(hops.values()))),
        n_overflow_edges=int(m["overflow"].sum()),
        qos_violation_rate=(n_viol / n_with_bound) if n_with_bound else 0.0,
        per_service=per_service,
    )


def max_delay_ms_of(req, cfg: dict) -> float | None:
    """Ràng buộc độ trễ của yêu cầu: lấy từ request, nếu không có thì từ
    cfg["traffic"]["services"][service]["max_delay_ms"] (nếu có)."""
    if req.max_delay_ms is not None:
        return float(req.max_delay_ms)
    svc = cfg.get("traffic", {}).get("services", {}).get(req.service, {})
    v = svc.get("max_delay_ms")
    return float(v) if v is not None else None


__all__ = ["queue_estimate", "link_metrics", "evaluate_routes", "RoutesEval", "max_delay_ms_of"]
