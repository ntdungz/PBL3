"""Ba baseline Dijkstra. Cả ba bỏ qua `weights`.

- MinHopDijkstra:     trọng số cạnh = 1
- MinDelayDijkstra:   d/c + L/R                 (STR-Agent, công cụ B_delay, pt. 8)
- QueueAwareDijkstra: d/c + L/R + L·Q/R         (DQ-Dijkstra)

Trạm mặt đất chỉ được là nút đầu/cuối: Dijkstra một nguồn chạy trên đồ thị cấm đi vào
mọi trạm mặt đất, rồi chặng cuối vệ tinh -> gs đích được chọn riêng. Nhờ vậy mỗi trạm
nguồn chỉ cần một lần Dijkstra cho mọi đích.
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from core.types import Flow, NetworkView, Weights, is_gs
from routing.base import EdgeWeightFn, flow_endpoints, hop_delay_free_s, hop_delay_s, packet_bits

_SourceTree = tuple[dict[str, float], dict[str, list[str]]]


def _source_tree(graph: nx.DiGraph, src: str, weight: EdgeWeightFn) -> _SourceTree:
    """Dijkstra từ `src`, không đi vào bất kỳ trạm mặt đất nào."""
    def w(u: str, v: str, d: dict) -> float | None:
        return None if is_gs(v) else weight(u, v, d)
    return nx.single_source_dijkstra(graph, src, weight=w)


def _finish(graph: nx.DiGraph, tree: _SourceTree, dst: str, weight: EdgeWeightFn) -> list[str] | None:
    """Ghép chặng cuối (vệ tinh -> dst) vào cây đường ngắn nhất."""
    if dst not in graph:
        return None
    dist, paths = tree
    best: tuple[float, str] | None = None
    for s in graph.predecessors(dst):
        if s in dist and not is_gs(s):
            c = dist[s] + weight(s, dst, graph.edges[s, dst])
            if best is None or c < best[0] or (c == best[0] and s < best[1]):
                best = (c, s)
    if best is None:
        return None
    return paths[best[1]] + [dst]


def gs_shortest_path(graph: nx.DiGraph, src: str, dst: str, weight: EdgeWeightFn) -> list[str] | None:
    """Đường ngắn nhất src -> dst (hai trạm mặt đất) không trung chuyển qua trạm khác."""
    if src not in graph or dst not in graph or src == dst:
        return None
    return _finish(graph, _source_tree(graph, src, weight), dst, weight)


@dataclass
class _DijkstraRouter:
    """Lớp chung: định nghĩa `edge_weight` ở lớp con."""
    cfg: dict

    def edge_weight(self, net: NetworkView) -> EdgeWeightFn:
        raise NotImplementedError

    def route(self, net: NetworkView, flows: list[Flow],
              weights: Weights | None = None) -> dict[int, list[str]]:
        g = net.graph
        w = self.edge_weight(net)
        trees: dict[str, _SourceTree] = {}
        out: dict[int, list[str]] = {}
        for f in flows:
            src, dst = flow_endpoints(f)
            if src not in g or dst not in g or src == dst:
                continue
            if src not in trees:
                trees[src] = _source_tree(g, src, w)
            p = _finish(g, trees[src], dst, w)
            if p is not None:
                out[f.id] = p
        return out


class MinHopDijkstra(_DijkstraRouter):
    def edge_weight(self, net: NetworkView) -> EdgeWeightFn:
        return lambda u, v, d: 1.0


class MinDelayDijkstra(_DijkstraRouter):
    def edge_weight(self, net: NetworkView) -> EdgeWeightFn:
        L = packet_bits(net.cfg)
        return lambda u, v, d: hop_delay_free_s(d, L)


class QueueAwareDijkstra(_DijkstraRouter):
    def edge_weight(self, net: NetworkView) -> EdgeWeightFn:
        L = packet_bits(net.cfg)
        return lambda u, v, d: hop_delay_s(d, L)


__all__ = ["MinHopDijkstra", "MinDelayDijkstra", "QueueAwareDijkstra", "gs_shortest_path"]
