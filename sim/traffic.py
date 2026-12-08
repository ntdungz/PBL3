"""Sinh luồng Poisson giữa các cặp thành phố. Cùng seed + cùng config ⇒ cùng chuỗi luồng.

Toàn bộ luồng của một lần chạy được sinh trước (không phụ thuộc phương pháp định tuyến).
Kích thước luồng tính bằng megabit (Mb), cùng đơn vị với `rate_mbps`, nên thời gian sống
danh định của luồng = size_mb / rate_mbps.
"""
from __future__ import annotations

import numpy as np

from core.types import SERVICE_TYPES, Flow, ServiceRequest


def city_weights(cfg: dict, cities: list[str], t: float) -> np.ndarray:
    """Trọng số chọn thành phố tại thời điểm t (mặc định 1; vùng nóng nhân `weight`)."""
    w = np.ones(len(cities))
    index = {c: i for i, c in enumerate(cities)}
    for hs in cfg["traffic"].get("hotspots") or []:
        if hs["city"] not in index:
            raise ValueError(f"Vùng nóng không có trong danh sách trạm: {hs['city']}")
        if float(hs.get("t_start", -np.inf)) <= t < float(hs.get("t_end", np.inf)):
            w[index[hs["city"]]] *= float(hs["weight"])
    return w


def select_cities(cfg: dict, gs_names: list[str]) -> list[str]:
    """Các thành phố sinh lưu lượng: `traffic.cities` (danh sách tên hoặc N đầu tiên), mặc định tất cả."""
    sel = cfg["traffic"].get("cities")
    if sel is None:
        return list(gs_names)
    if isinstance(sel, int):
        return list(gs_names[:sel])
    missing = [c for c in sel if c not in gs_names]
    if missing:
        raise ValueError(f"Thành phố không có trong danh sách trạm: {missing}")
    return list(sel)


def generate_flows(cfg: dict, gs_names: list[str], seed: int | None = None) -> list[Flow]:
    """Sinh mọi luồng đến trong [0, duration_s) theo Poisson(arrival_rate_per_s × load_scale)."""
    tr = cfg["traffic"]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    duration = float(cfg["sim"]["duration_s"])
    lam = float(tr["arrival_rate_per_s"]) * float(tr.get("load_scale", 1.0))
    cities = select_cities(cfg, gs_names)
    if len(cities) < 2:
        raise ValueError("Cần ít nhất 2 thành phố để sinh lưu lượng")

    mix = np.array([float(tr["service_mix"].get(s, 0.0)) for s in SERVICE_TYPES])
    mix = mix / mix.sum()
    size_cfg = tr.get("flow_size_mb", {"mean": 50})
    dist = size_cfg.get("dist", "exponential")
    min_slots = float(size_cfg.get("min_slots", 1.0))
    dt = float(cfg["sim"]["dt_s"])

    flows: list[Flow] = []
    t = 0.0
    while lam > 0:
        t += rng.exponential(1.0 / lam)
        if t >= duration:
            break
        svc = SERVICE_TYPES[int(rng.choice(len(SERVICE_TYPES), p=mix))]
        w = city_weights(cfg, cities, t)
        src = int(rng.choice(len(cities), p=w / w.sum()))
        w[src] = 0.0
        dst = int(rng.choice(len(cities), p=w / w.sum()))
        spec = tr["services"][svc]
        rate = float(spec["rate_mbps"])
        mean_size = float(spec.get("size_mb", size_cfg["mean"]))
        size = mean_size if dist == "fixed" else float(rng.exponential(mean_size))
        size = max(size, rate * dt * min_slots)
        req = ServiceRequest(src=cities[src], dst=cities[dst], service=svc, rate_mbps=rate,
                             max_delay_ms=spec.get("max_delay_ms"))
        flows.append(Flow(id=len(flows), request=req, start_t=float(t), size_mb=size))
    return flows
