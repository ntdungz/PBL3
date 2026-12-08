"""Mạng giả thỏa `NetworkView` để phát triển và kiểm thử tầng GA độc lập với sim/.

- Vệ tinh xếp lưới +Grid: P mặt phẳng × S vệ tinh, quỹ đạo tròn (vị trí 3D đơn giản),
  liên kết cùng mặt phẳng (vòng) + liên kết sang mặt phẳng kề (không nối qua "đường may"
  giữa mặt phẳng cuối và đầu, giống Iridium).
- 3–5 trạm mặt đất, mỗi trạm nối với `gs_links` vệ tinh gần nhất (không xét góc ngẩng).
- Tiện ích: tạo vùng nghẽn, đặt pin thấp, xóa nút hỏng, sinh luồng, tóm tắt trạng thái giả.

Đây KHÔNG phải mô phỏng; chỉ là dữ liệu thử có đủ thuộc tính theo core/types.py.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import yaml

from core.types import SERVICE_TYPES, Flow, ServiceRequest, gs_node, is_sat, sat_node

ROOT = Path(__file__).resolve().parents[1]
C_MPS = 299_792_458.0
R_EARTH_M = 6_371_000.0

DEFAULT_CITIES: dict[str, tuple[float, float]] = {
    "Hanoi": (21.03, 105.85),
    "Tokyo": (35.68, 139.69),
    "London": (51.51, -0.13),
    "NewYork": (40.71, -74.01),
    "Sydney": (-33.87, 151.21),
}


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())


@dataclass
class FakeNet:
    t: float
    graph: nx.DiGraph
    cfg: dict


def _ecef(lat_deg: float, lon_deg: float, r: float) -> np.ndarray:
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    return np.array([r * math.cos(la) * math.cos(lo), r * math.cos(la) * math.sin(lo), r * math.sin(la)])


def _add_link(g: nx.DiGraph, a: str, b: str, kind: str, dist: float, rate_bps: float, qcap: int) -> None:
    for u, v in ((a, b), (b, a)):
        g.add_edge(u, v, kind=kind, distance_m=dist, prop_delay_s=dist / C_MPS, rate_bps=rate_bps,
                   queue_pkts=0.0, queue_cap_pkts=qcap, background_load_bps=0.0)


def build_fake_net(cfg: dict | None = None, *, num_planes: int | None = None,
                   sats_per_plane: int | None = None, cities: dict[str, tuple[float, float]] | None = None,
                   gs_links: int = 2, t: float = 0.0) -> FakeNet:
    """Dựng mạng giả. Mặc định lấy số mặt phẳng / vệ tinh / độ cao / tốc độ liên kết từ cfg."""
    cfg = copy.deepcopy(cfg if cfg is not None else load_cfg())
    c = cfg["constellation"]
    P = int(num_planes or c["num_planes"])
    S = int(sats_per_plane or c["sats_per_plane"])
    r_orb = R_EARTH_M + float(c["altitude_km"]) * 1e3
    inc = math.radians(float(c["inclination_deg"]))
    isl = float(cfg["links"]["isl_rate_mbps"]) * 1e6
    gsl = float(cfg["links"]["gsl_rate_mbps"]) * 1e6
    qcap = int(cfg["queue"]["capacity_packets"])
    bcap = float(cfg["energy"]["battery_capacity_j"])
    soc0 = float(cfg["energy"]["initial_soc"])

    g = nx.DiGraph()
    pos: dict[str, np.ndarray] = {}
    for p in range(P):
        raan = math.pi * p / P
        for s in range(S):
            u = 2 * math.pi * s / S + math.pi * p / S
            x = r_orb * (math.cos(raan) * math.cos(u) - math.sin(raan) * math.sin(u) * math.cos(inc))
            y = r_orb * (math.sin(raan) * math.cos(u) + math.cos(raan) * math.sin(u) * math.cos(inc))
            z = r_orb * math.sin(u) * math.sin(inc)
            n = sat_node(p * S + s)
            pos[n] = np.array([x, y, z])
            g.add_node(n, kind="sat", battery_j=bcap * soc0, battery_cap_j=bcap, plane=p, slot=s)

    def d(a: str, b: str) -> float:
        return float(np.linalg.norm(pos[a] - pos[b]))

    for p in range(P):
        for s in range(S):
            a = sat_node(p * S + s)
            b = sat_node(p * S + (s + 1) % S)
            _add_link(g, a, b, "isl", d(a, b), isl, qcap)
            if p + 1 < P:
                b = sat_node((p + 1) * S + s)
                _add_link(g, a, b, "isl", d(a, b), isl, qcap)

    sats = [n for n in g.nodes if is_sat(n)]
    for city, (lat, lon) in (cities or DEFAULT_CITIES).items():
        gn = gs_node(city)
        pos[gn] = _ecef(lat, lon, R_EARTH_M)
        g.add_node(gn, kind="gs", battery_j=float("inf"), battery_cap_j=float("inf"))
        for s in sorted(sats, key=lambda n: d(gn, n))[:gs_links]:
            _add_link(g, gn, s, "gsl", d(gn, s), gsl, qcap)

    net = FakeNet(t=t, graph=g, cfg=cfg)
    net.pos = pos  # type: ignore[attr-defined]
    return net


# ---------------------------------------------------------------- thao tác trạng thái
def sats_near(net: FakeNet, center: str, radius: int) -> list[str]:
    """Vệ tinh cách `center` không quá `radius` chặng ISL."""
    sat_graph = net.graph.subgraph(n for n in net.graph if is_sat(n))
    return sorted(nx.single_source_shortest_path_length(sat_graph, center, cutoff=radius))


def congest(net: FakeNet, sats: list[str], *, queue_pkts: float | None = None,
            background_load_bps: float | None = None, util: float | None = None) -> None:
    """Đặt hàng đợi / tải nền cao trên mọi cạnh đi ra từ các vệ tinh trong `sats`.
    `util` (0..1) là tải nền tính theo tỉ lệ tốc độ liên kết."""
    for s in sats:
        for _, _, a in net.graph.out_edges(s, data=True):
            if queue_pkts is not None:
                a["queue_pkts"] = float(min(queue_pkts, a["queue_cap_pkts"]))
            if background_load_bps is not None:
                a["background_load_bps"] = float(background_load_bps)
            if util is not None:
                a["background_load_bps"] = float(util) * a["rate_bps"]


def set_battery(net: FakeNet, sats: list[str], soc: float) -> None:
    for s in sats:
        nd = net.graph.nodes[s]
        nd["battery_j"] = soc * nd["battery_cap_j"]


def fail_nodes(net: FakeNet, sats: list[str]) -> None:
    """Xóa nút hỏng (đồ thị chỉ chứa nút còn sống)."""
    net.graph.remove_nodes_from(sats)
    net.failed = getattr(net, "failed", 0) + len(sats)  # type: ignore[attr-defined]


def make_flows(net: FakeNet, n: int, seed: int = 0, *, service: str | None = None,
               pairs: list[tuple[str, str]] | None = None, rate_mbps: float | None = None) -> list[Flow]:
    """Sinh `n` luồng giữa các cặp trạm mặt đất; loại dịch vụ theo traffic.service_mix,
    tốc độ / max_delay theo traffic.services."""
    rng = np.random.default_rng(seed)
    cities = sorted(nd[3:] for nd in net.graph if nd.startswith("gs:"))
    tr = net.cfg["traffic"]
    mix = np.array([tr["service_mix"][s] for s in SERVICE_TYPES], dtype=float)
    mix /= mix.sum()
    flows: list[Flow] = []
    for i in range(n):
        if pairs:
            src, dst = pairs[i % len(pairs)]
        else:
            a, b = rng.choice(len(cities), size=2, replace=False)
            src, dst = cities[a], cities[b]
        svc = service or SERVICE_TYPES[int(rng.choice(len(SERVICE_TYPES), p=mix))]
        spec = tr["services"][svc]
        req = ServiceRequest(src=src, dst=dst, service=svc,  # type: ignore[arg-type]
                             rate_mbps=float(rate_mbps if rate_mbps is not None else spec["rate_mbps"]),
                             max_delay_ms=spec.get("max_delay_ms"))
        flows.append(Flow(id=i, request=req, start_t=net.t, size_mb=float(tr["flow_size_mb"]["mean"])))
    return flows


def fake_state(net: FakeNet) -> dict:
    """Tóm tắt trạng thái giả, cùng tên khóa với summarize_state() trong sim/state.py.
    Hàng đợi của một vệ tinh = tổng queue_pkts trên các cạnh đi ra."""
    g, cfg = net.graph, net.cfg
    sats = [n for n in g if is_sat(n)]
    q = np.array([sum(a["queue_pkts"] for _, _, a in g.out_edges(s, data=True)) for s in sats])
    hot = int(cfg["queue"]["hot_queue_packets"])
    thr = float(cfg["queue"]["congestion_threshold"])
    n_cong = sum(1 for _, _, a in g.edges(data=True) if a["queue_pkts"] / a["queue_cap_pkts"] >= thr)
    safe = float(cfg["energy"]["safe_soc"])
    n_low = sum(1 for s in sats if g.nodes[s]["battery_j"] < safe * g.nodes[s]["battery_cap_j"])
    return {
        "queue_mean": float(q.mean()) if len(q) else 0.0,
        "queue_p90": float(np.percentile(q, 90)) if len(q) else 0.0,
        "n_hot_sats": int((q > hot).sum()),
        "n_congested_links": n_cong,
        "n_low_battery_sats": n_low,
        "n_failed_nodes": int(getattr(net, "failed", 0)),
        "load_ratio": float(np.mean([a["background_load_bps"] / a["rate_bps"] for _, _, a in g.edges(data=True)])),
    }
