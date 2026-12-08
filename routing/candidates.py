"""K đường ứng viên cho mỗi cặp trạm (CORE-LEO Algorithm 2), gồm ba bước:

1. K-shortest-paths (Yen) theo độ trễ d/c + L/R + L·Q/R, lấy tối đa `ksp_k` đường.
2. Né nghẽn: nhân trọng số các cạnh nghẽn trên đường vừa tìm với `congestion_penalty`
   rồi tìm lại, tối đa `congestion_rounds` vòng. Khác bản gốc (lặp qua MỌI cạnh theo
   thứ tự nghẽn giảm dần, mỗi cạnh một lần Dijkstra): chỉ xét tập cạnh nghẽn nhất của
   khe (mức nghẽn ≥ queue.congestion_threshold, tối đa `max_congested_edges` cạnh), và
   chỉ phạt những cạnh trong tập đó nằm trên đường hiện tại, vì phạt cạnh ngoài đường
   không làm đổi đường ngắn nhất.
   Mức nghẽn của cạnh = max(Q/Q_cap, (background_load + tải dự kiến)/R). "Tải dự kiến" có
   khi gọi `for_flows()`: đặt mọi luồng của lô hiện tại lên đường DQ ngắn nhất rồi cộng
   tốc độ. Nhờ vậy cạnh cổ chai do chính các luồng mới gây ra cũng được né, GA có đường
   thay thế để chia tải (nếu chỉ dùng hàng đợi hiện tại thì các ứng viên thường chung
   chặng cuối và GA không chia được).
3. Nhiễu: nhân mỗi trọng số với max(0.05, 1 + N(0, noise_std)) rồi tìm lại, đến khi đủ K
   đường khác nhau hoặc hết `max_noise_tries` lần.
   Bù: nếu vẫn chưa đủ K (nhiễu nhỏ ít khi đổi được đường ngắn nhất trên lưới +Grid) thì
   lấy tiếp đường từ KSP.

Thứ tự trả về: [KSP[0], các đường né nghẽn, KSP[1:], các đường nhiễu, KSP bù], tối đa K.
Chỉ số 0 luôn là đường DQ ngắn nhất.

Cache theo (src, dst) trong cùng một khe (cùng `net.t` và cùng đối tượng đồ thị) và cùng
lô luồng (chữ ký = các bộ (src, dst, rate) đã sắp xếp).
Seed nhiễu = (seed, t tính bằng ms, crc32(src|dst)): kết quả chỉ phụ thuộc đầu vào,
không phụ thuộc thứ tự gọi.
"""
from __future__ import annotations

import itertools
import zlib
from dataclasses import dataclass

import networkx as nx
import numpy as np

from core.types import Flow, NetworkView
from routing.base import flow_endpoints, hop_delay_s, is_valid_path, no_gs_transit, packet_bits, path_edges, unique_paths
from routing.dijkstra import QueueAwareDijkstra, gs_shortest_path

Edge = tuple[str, str]


@dataclass(frozen=True)
class CandidateParams:
    k: int
    ksp_k: int
    congestion_penalty: float
    congestion_rounds: int
    max_congested_edges: int
    congestion_threshold: float
    noise_std: float
    max_noise_tries: int

    @classmethod
    def from_cfg(cls, cfg: dict) -> "CandidateParams":
        c = cfg["candidates"]
        k = int(c["k"])
        return cls(
            k=k,
            ksp_k=min(k, int(c.get("ksp_k", k))),
            congestion_penalty=float(c["congestion_penalty"]),
            congestion_rounds=int(c.get("congestion_rounds", 2)),
            max_congested_edges=int(c.get("max_congested_edges", 50)),
            congestion_threshold=float(cfg["queue"]["congestion_threshold"]),
            noise_std=float(c["noise_std"]),
            max_noise_tries=int(c.get("max_noise_tries", 4 * k)),
        )


class CandidateGenerator:
    """Sinh và cache đường ứng viên. Mỗi router nên có một bộ sinh riêng."""

    def __init__(self, cfg: dict, seed: int | None = None) -> None:
        self.p = CandidateParams.from_cfg(cfg)
        self.seed = int(cfg["seed"] if seed is None else seed)
        self._slot_key: tuple | None = None
        self._cache: dict[tuple[str, str], list[list[str]]] = {}
        self._w: dict[Edge, float] = {}
        self._cong: dict[Edge, float] = {}
        self._edges: list[Edge] = []
        self._t_ms = 0
        self._demand_sig: tuple | None = None
        self.last_sources: dict[tuple[str, str], dict[str, int]] = {}   # số đường mỗi bước đóng góp
        self.stats = {"hits": 0, "misses": 0}

    # ------------------------------------------------------------ chuẩn bị theo khe
    def _prepare(self, net: NetworkView) -> None:
        g = net.graph
        key = (net.t, id(g), g.number_of_nodes(), g.number_of_edges())
        if key == self._slot_key:
            return
        self._slot_key = key
        self._demand_sig = None
        self._t_ms = int(round(net.t * 1000))
        L = packet_bits(net.cfg)
        self._edges = list(g.edges())
        self._w = {(u, v): hop_delay_s(d, L) for u, v, d in g.edges(data=True)}

    def _set_demand(self, net: NetworkView, flows: list[Flow]) -> None:
        """Tính tập cạnh nghẽn theo tải nền + tải dự kiến của `flows`; xóa cache khi lô đổi."""
        sig = tuple(sorted((*flow_endpoints(f), f.request.rate_mbps) for f in flows))
        if sig == self._demand_sig:
            return
        self._demand_sig = sig
        self._cache.clear()
        g = net.graph
        demand: dict[Edge, float] = {}
        if flows:
            routes = QueueAwareDijkstra(net.cfg).route(net, flows, None)
            rate = {f.id: f.request.rate_mbps * 1e6 for f in flows}
            for fid, path in routes.items():
                for e in path_edges(path):
                    demand[e] = demand.get(e, 0.0) + rate[fid]
        scores = []
        for u, v, d in g.edges(data=True):
            load = d["background_load_bps"] + demand.get((u, v), 0.0)
            sc = max(d["queue_pkts"] / d["queue_cap_pkts"], load / d["rate_bps"])
            if sc >= self.p.congestion_threshold:
                scores.append((sc, (u, v)))
        scores.sort(key=lambda x: (-x[0], x[1]))
        self._cong = {e: sc for sc, e in scores[: self.p.max_congested_edges]}

    # ------------------------------------------------------------ API
    def for_flows(self, net: NetworkView, flows: list[Flow]) -> list[list[list[str]]]:
        """Ứng viên cho từng luồng (cùng thứ tự `flows`), có xét tải dự kiến của cả lô."""
        self._prepare(net)
        self._set_demand(net, flows)
        return [self._lookup(net, *flow_endpoints(f)) for f in flows]

    def get(self, net: NetworkView, src: str, dst: str) -> list[list[str]]:
        """Tối đa K đường hợp lệ, khác nhau, từ gs `src` tới gs `dst`. Nếu chưa gọi
        `for_flows()` trong khe này thì tập cạnh nghẽn chỉ dựa trên trạng thái hiện tại."""
        self._prepare(net)
        if self._demand_sig is None:
            self._set_demand(net, [])
        return self._lookup(net, src, dst)

    def _lookup(self, net: NetworkView, src: str, dst: str) -> list[list[str]]:
        key = (src, dst)
        if key in self._cache:
            self.stats["hits"] += 1
            return self._cache[key]
        self.stats["misses"] += 1
        paths = self._generate(net.graph, src, dst)
        self._cache[key] = paths
        return paths

    # ------------------------------------------------------------ ba bước
    def _generate(self, g: nx.DiGraph, src: str, dst: str) -> list[list[str]]:
        if src not in g or dst not in g or src == dst:
            return []
        p = self.p
        base = self._w

        # 1. KSP theo độ trễ (giữ generator để lấy thêm ở bước bù)
        wfn = no_gs_transit(lambda u, v, d: base[(u, v)], dst)
        yen = nx.shortest_simple_paths(g, src, dst, weight=wfn)
        try:
            ksp = list(itertools.islice(yen, p.ksp_k))
        except nx.NetworkXNoPath:
            return []
        if not ksp:
            return []

        # 2. né nghẽn
        cong_paths: list[list[str]] = []
        inflated: set[Edge] = set()
        last = ksp[0]
        for _ in range(p.congestion_rounds):
            on_path = [e for e in path_edges(last) if e in self._cong and e not in inflated]
            if not on_path:
                break
            inflated.update(on_path)
            alpha = p.congestion_penalty
            q = gs_shortest_path(g, src, dst,
                                 lambda u, v, d: base[(u, v)] * (alpha if (u, v) in inflated else 1.0))
            if q is None:
                break
            cong_paths.append(q)
            last = q

        paths = unique_paths([ksp[0], *cong_paths, *ksp[1:]])[: p.k]
        seen = {tuple(x) for x in paths}
        n_cong = sum(tuple(c) in seen for c in unique_paths(cong_paths) if c not in ksp)
        src_count = {"ksp": len(paths) - n_cong, "congestion": n_cong, "noise": 0, "ksp_fill": 0}

        # 3. biến thể nhiễu cho đủ K
        if len(paths) < p.k and p.noise_std > 0:
            rng = np.random.default_rng([self.seed, self._t_ms, zlib.crc32(f"{src}|{dst}".encode())])
            for _ in range(p.max_noise_tries):
                f = np.maximum(0.05, 1.0 + rng.normal(0.0, p.noise_std, len(self._edges)))
                noisy = {e: base[e] * fe for e, fe in zip(self._edges, f)}
                q = gs_shortest_path(g, src, dst, lambda u, v, d: noisy[(u, v)])
                if q is not None and tuple(q) not in seen:
                    seen.add(tuple(q))
                    paths.append(q)
                    src_count["noise"] += 1
                    if len(paths) >= p.k:
                        break

        # Bù: nhiễu nhỏ thường không đổi được đường ngắn nhất trên lưới +Grid; nếu vẫn thiếu
        # thì lấy tiếp đường từ KSP cho đủ K (khi đồ thị còn đường).
        while len(paths) < p.k:
            q = next(yen, None)
            if q is None:
                break
            if tuple(q) not in seen:
                seen.add(tuple(q))
                paths.append(q)
                src_count["ksp_fill"] += 1

        self.last_sources[(src, dst)] = src_count
        return [x for x in paths if is_valid_path(g, x, src, dst)]


__all__ = ["CandidateGenerator", "CandidateParams"]
