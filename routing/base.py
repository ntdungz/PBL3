"""Interface Router và tiện ích dùng chung cho mọi router (chỉ dựa vào NetworkView).

Công thức độ trễ một chặng (docstring của NetworkView):
    prop_delay_s + L/rate_bps + L*queue_pkts/rate_bps
với L = cfg["links"]["packet_size_bits"].
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

import networkx as nx

from core.types import Flow, NetworkView, Router, Weights, gs_node, is_gs, is_sat

__all__ = [
    "Router", "NetworkView", "Flow", "Weights", "EdgeWeightFn",
    "packet_bits", "hop_delay_s", "hop_delay_free_s", "path_delay_s", "path_edges",
    "path_sats", "is_valid_path", "flow_endpoints", "no_gs_transit",
]

EdgeWeightFn = Callable[[str, str, dict], float]
"""Hàm trọng số cạnh kiểu networkx: (u, v, attrs) -> float."""


def packet_bits(cfg: dict) -> float:
    """Kích thước gói L (bit) lấy từ config."""
    return float(cfg["links"]["packet_size_bits"])


def hop_delay_s(d: dict, L: float) -> float:
    """Độ trễ một chặng gồm lan truyền + truyền + chờ hàng đợi hiện tại (s)."""
    R = d["rate_bps"]
    return d["prop_delay_s"] + L / R + L * d["queue_pkts"] / R


def hop_delay_free_s(d: dict, L: float) -> float:
    """Độ trễ một chặng khi không có hàng đợi: d/c + L/R (s)."""
    return d["prop_delay_s"] + L / d["rate_bps"]


def path_edges(path: list[str]) -> list[tuple[str, str]]:
    return list(zip(path[:-1], path[1:]))


def path_sats(path: list[str]) -> list[str]:
    return [n for n in path if is_sat(n)]


def path_delay_s(graph: nx.DiGraph, path: list[str], L: float, *, with_queue: bool = True) -> float:
    """Độ trễ cả đường theo trạng thái hàng đợi hiện tại (chưa tính tải mới)."""
    f = hop_delay_s if with_queue else hop_delay_free_s
    return sum(f(graph.edges[u, v], L) for u, v in path_edges(path))


def flow_endpoints(flow: Flow) -> tuple[str, str]:
    return gs_node(flow.request.src), gs_node(flow.request.dst)


def is_valid_path(graph: nx.DiGraph, path: list[str], src: str, dst: str) -> bool:
    """Đường hợp lệ: đúng đầu cuối, cạnh liên tiếp tồn tại, không lặp nút,
    trạm mặt đất chỉ xuất hiện ở hai đầu."""
    if len(path) < 2 or path[0] != src or path[-1] != dst:
        return False
    if len(set(path)) != len(path):
        return False
    if any(is_gs(n) for n in path[1:-1]):
        return False
    return all(graph.has_edge(u, v) for u, v in path_edges(path))


def no_gs_transit(weight: EdgeWeightFn, dst: str) -> Callable[[str, str, dict], float | None]:
    """Bọc hàm trọng số: ẩn (trả None) mọi cạnh đi vào trạm mặt đất khác `dst`,
    để trạm mặt đất không bao giờ làm nút trung chuyển."""
    def fn(u: str, v: str, d: dict) -> float | None:
        if is_gs(v) and v != dst:
            return None
        return weight(u, v, d)
    return fn


def unique_paths(paths: Iterable[list[str]]) -> list[list[str]]:
    """Giữ thứ tự, bỏ đường trùng."""
    seen: set[tuple[str, ...]] = set()
    out: list[list[str]] = []
    for p in paths:
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            out.append(list(p))
    return out
