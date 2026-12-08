"""Đồ thị mạng tại khe hiện tại; thỏa `core.types.NetworkView`.

Mỗi cạnh có hướng có một id cố định (`eid`) để mô hình hàng đợi làm việc bằng mảng numpy:
    ISL k (cặp a<b):  eid = 2k (a→b), 2k+1 (b→a)
    GSL (g, n):       eid = 2E + 2(g·N + n) (gs→sat), +1 (sat→gs)
`set_slot(k)` chỉ thêm/bớt các cạnh thay đổi (chủ yếu GSL) và cập nhật khoảng cách cho
cạnh giữ nguyên. Hàng đợi của cạnh biến mất bị xóa (gói trong đó coi như rơi).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from core.types import gs_node, sat_node
from topology.common import (
    EARTH_RADIUS_M, SPEED_OF_LIGHT_M_S, TopologyData, elevation_and_range, gs_up_vectors,
    segment_min_radius,
)


@dataclass
class NetworkStats:
    """Số liệu engine cập nhật mỗi khe, để `summarize_state` đọc."""
    edge_load_bps: np.ndarray                  # (n_eids,) tải đã định tuyến trên mỗi cạnh
    service_counts: dict[str, int] = field(default_factory=dict)  # số luồng đang hoạt động
    recent_loss_rate: float = 0.0
    recent_delay_ms: float = 0.0


class Network:
    """Mạng LEO tại khe `slot` (thời điểm `t`). Thuộc tính công khai: t, graph, cfg."""

    def __init__(self, topo: TopologyData, cfg: dict) -> None:
        self.topo = topo
        self.cfg = cfg
        self.t: float = float(topo.times_s[0])
        self.slot: int = -1
        self.graph: nx.DiGraph = nx.DiGraph()

        c, links, q, en = cfg["constellation"], cfg["links"], cfg["queue"], cfg["energy"]
        self.num_sats = topo.num_sats
        self.num_gs = topo.num_gs
        self.num_isl = len(topo.isl_pairs)
        self.packet_bits = float(links["packet_size_bits"])
        self.min_elevation_deg = float(c["min_elevation_deg"])
        self.queue_cap_pkts = float(q["capacity_packets"])
        self.battery_cap_j = float(en["battery_capacity_j"])

        self.sat_names = [sat_node(i) for i in range(self.num_sats)]
        self.gs_names = [gs_node(name) for name in topo.gs_names]
        self.node_index: dict[str, int] = {n: i for i, n in enumerate(self.sat_names)}
        self.node_index.update({n: i for i, n in enumerate(self.gs_names)})

        # --- bảng cạnh cố định
        e_isl, g_n = self.num_isl, self.num_gs * self.num_sats
        self.n_eids = 2 * e_isl + 2 * g_n
        src: list[str] = []
        dst: list[str] = []
        for a, b in topo.isl_pairs:
            src += [self.sat_names[a], self.sat_names[b]]
            dst += [self.sat_names[b], self.sat_names[a]]
        for g in range(self.num_gs):
            for n in range(self.num_sats):
                src += [self.gs_names[g], self.sat_names[n]]
                dst += [self.sat_names[n], self.gs_names[g]]
        self.edge_src: list[str] = src
        self.edge_dst: list[str] = dst
        self.eid_of: dict[tuple[str, str], int] = {(u, v): i for i, (u, v) in enumerate(zip(src, dst))}
        self.edge_is_isl = np.zeros(self.n_eids, dtype=bool)
        self.edge_is_isl[: 2 * e_isl] = True
        # vệ tinh phát trên cạnh (để trừ năng lượng / đếm hàng đợi vệ tinh); -1 nếu phát từ GS
        self.edge_src_sat = np.full(self.n_eids, -1, dtype=np.int64)
        self.edge_src_sat[0: 2 * e_isl: 2] = topo.isl_pairs[:, 0]
        self.edge_src_sat[1: 2 * e_isl: 2] = topo.isl_pairs[:, 1]
        self.edge_src_sat[2 * e_isl + 1:: 2] = np.tile(np.arange(self.num_sats), self.num_gs)
        self.rate_bps = np.where(self.edge_is_isl, float(links["isl_rate_mbps"]),
                                 float(links["gsl_rate_mbps"])) * 1e6

        # --- trạng thái động
        self.queue_pkts = np.zeros(self.n_eids)
        # hàng đợi theo lớp ưu tiên; None khi chỉ có 1 lớp (FIFO). queue_pkts luôn = tổng.
        n_cls = int(((q.get("priority") or {}).get("n_classes")) or 1)
        self.n_classes = max(1, n_cls)
        self.queue_by_class = np.zeros((self.n_eids, self.n_classes)) if self.n_classes > 1 else None
        self.distance_m = np.zeros(self.n_eids)
        self.edge_active = np.zeros(self.n_eids, dtype=bool)
        self.battery_j = np.full(self.num_sats, self.battery_cap_j * float(en["initial_soc"]))
        self.failed_nodes: set[str] = set()
        self.failed_links: set[frozenset[str]] = set()
        self.dropped_on_removal_pkts: float = 0.0     # gói bị xóa khi cạnh biến mất
        self.stats = NetworkStats(edge_load_bps=np.zeros(self.n_eids))
        self._edata: dict[int, dict] = {}

        # --- tính trước khả dụng ISL cho mọi khe (tầm tối đa + không cắt qua khí quyển)
        self._isl_dist, self._isl_ok = self._precompute_isl(c)
        self._gs_up = gs_up_vectors(topo.gs_latlon_deg)

        for i, name in enumerate(self.sat_names):
            self.graph.add_node(name, kind="sat", index=i, plane=topo.plane_of(i),
                                battery_j=float(self.battery_j[i]), battery_cap_j=self.battery_cap_j)
        for g, name in enumerate(self.gs_names):
            self.graph.add_node(name, kind="gs", index=g, city=topo.gs_names[g],
                                battery_j=float("inf"), battery_cap_j=float("inf"))
        self.set_slot(0)

    # ------------------------------------------------------------------ tính trước

    def _precompute_isl(self, c: dict) -> tuple[np.ndarray, np.ndarray]:
        pos = self.topo.sat_pos_m
        a, b = self.topo.isl_pairs[:, 0], self.topo.isl_pairs[:, 1]
        dist = np.linalg.norm(pos[:, a] - pos[:, b], axis=-1)                    # (T, E)
        same_plane = (a // self.topo.sats_per_plane) == (b // self.topo.sats_per_plane)
        rng = c.get("isl_max_range_km") or {}
        intra = float(rng.get("intra_plane", np.inf)) * 1000.0
        inter = float(rng.get("inter_plane", np.inf)) * 1000.0
        ok = dist <= np.where(same_plane, intra, inter)[None, :]
        min_alt = c.get("isl_min_altitude_km")
        if min_alt is not None:
            ok &= segment_min_radius(pos[:, a], pos[:, b]) >= EARTH_RADIUS_M + float(min_alt) * 1000.0
        return dist, ok

    # ------------------------------------------------------------------ cập nhật theo khe

    def set_failures(self, failed_nodes: set[str], failed_links: set[frozenset[str]]) -> None:
        """Đặt tập nút/liên kết hỏng; có hiệu lực ở lần `set_slot` kế tiếp (hoặc gọi `refresh`)."""
        self.failed_nodes = set(failed_nodes)
        self.failed_links = set(failed_links)

    def refresh(self) -> None:
        """Dựng lại cạnh cho khe hiện tại (sau khi đổi tập hỏng giữa khe)."""
        self._apply_slot(self.slot)

    def set_slot(self, k: int) -> None:
        """Chuyển mạng tới khe k: vị trí, ISL khả dụng, GSL nhìn thấy, bỏ phần tử hỏng."""
        self.slot = int(k)
        self.t = float(self.topo.times_s[k])
        self._apply_slot(k)

    def _apply_slot(self, k: int) -> None:
        e_isl = self.num_isl
        want = np.zeros(self.n_eids, dtype=bool)
        dist = np.zeros(self.n_eids)

        isl_ok = np.repeat(self._isl_ok[k], 2)
        want[: 2 * e_isl] = isl_ok
        dist[: 2 * e_isl] = np.repeat(self._isl_dist[k], 2)

        elev, rng = elevation_and_range(self.topo.gs_pos_m, self._gs_up, self.topo.sat_pos_m[k])
        vis = (elev >= self.min_elevation_deg).ravel()                  # (G*N,) theo g*N+n
        want[2 * e_isl:: 2] = vis
        want[2 * e_isl + 1:: 2] = vis
        dist[2 * e_isl:: 2] = rng.ravel()
        dist[2 * e_isl + 1:: 2] = rng.ravel()

        if self.failed_nodes or self.failed_links:
            for eid in np.flatnonzero(want):
                u, v = self.edge_src[eid], self.edge_dst[eid]
                if u in self.failed_nodes or v in self.failed_nodes or \
                        frozenset((u, v)) in self.failed_links:
                    want[eid] = False

        removed = np.flatnonzero(self.edge_active & ~want)
        added = np.flatnonzero(~self.edge_active & want)

        for eid in removed:
            self.graph.remove_edge(self.edge_src[eid], self.edge_dst[eid])
            self._edata.pop(int(eid), None)
        self.dropped_on_removal_pkts += float(self.queue_pkts[removed].sum())
        self.queue_pkts[removed] = 0.0
        if self.queue_by_class is not None:
            self.queue_by_class[removed] = 0.0

        # nút hỏng: bỏ khỏi đồ thị; nút hồi phục: thêm lại
        for name in self.failed_nodes:
            if self.graph.has_node(name):
                self.graph.remove_node(name)
        for name in self.sat_names + self.gs_names:
            if name not in self.failed_nodes and not self.graph.has_node(name):
                self._add_node(name)

        self.distance_m = dist
        for eid in added:
            eid = int(eid)
            u, v = self.edge_src[eid], self.edge_dst[eid]
            self.graph.add_edge(
                u, v, eid=eid, kind="isl" if self.edge_is_isl[eid] else "gsl",
                distance_m=0.0, prop_delay_s=0.0, rate_bps=float(self.rate_bps[eid]),
                queue_pkts=0.0, queue_cap_pkts=self.queue_cap_pkts,
                background_load_bps=0.0, load_bps=0.0,
            )
            self._edata[eid] = self.graph[u][v]
        self.edge_active = want
        for eid, d in self._edata.items():
            d["distance_m"] = float(dist[eid])
            d["prop_delay_s"] = float(dist[eid]) / SPEED_OF_LIGHT_M_S
        self.sync_attrs()

    def _add_node(self, name: str) -> None:
        if name.startswith("sat:"):
            i = self.node_index[name]
            self.graph.add_node(name, kind="sat", index=i, plane=self.topo.plane_of(i),
                                battery_j=float(self.battery_j[i]), battery_cap_j=self.battery_cap_j)
        else:
            g = self.node_index[name]
            self.graph.add_node(name, kind="gs", index=g, city=self.topo.gs_names[g],
                                battery_j=float("inf"), battery_cap_j=float("inf"))

    def sync_attrs(self) -> None:
        """Ghi hàng đợi, tải, pin từ mảng numpy vào thuộc tính đồ thị."""
        q, load = self.queue_pkts, self.stats.edge_load_bps
        for eid, d in self._edata.items():
            d["queue_pkts"] = float(q[eid])
            d["load_bps"] = float(load[eid])
        nodes = self.graph.nodes
        for i, name in enumerate(self.sat_names):
            if name in nodes:
                nodes[name]["battery_j"] = float(self.battery_j[i])

    def set_background_load(self, load_bps: np.ndarray) -> None:
        """Đặt `background_load_bps` cho mọi cạnh đang hoạt động (engine gọi trước route())."""
        for eid, d in self._edata.items():
            d["background_load_bps"] = float(load_bps[eid])

    # ------------------------------------------------------------------ tiện ích

    def path_to_eids(self, path: list[str]) -> np.ndarray | None:
        """Đổi đường đi (danh sách nút) thành mảng eid; None nếu có cạnh không hoạt động."""
        if len(path) < 2:
            return None
        eids = np.empty(len(path) - 1, dtype=np.int64)
        for i in range(len(path) - 1):
            eid = self.eid_of.get((path[i], path[i + 1]))
            if eid is None or not self.edge_active[eid]:
                return None
            eids[i] = eid
        return eids

    def alive_sats(self) -> np.ndarray:
        """Mặt nạ (N,) vệ tinh còn sống."""
        return np.array([n not in self.failed_nodes for n in self.sat_names])

    def active_eids(self) -> np.ndarray:
        return np.flatnonzero(self.edge_active)

    def __repr__(self) -> str:
        return (f"Network(t={self.t}, slot={self.slot}, nodes={self.graph.number_of_nodes()}, "
                f"edges={self.graph.number_of_edges()})")
