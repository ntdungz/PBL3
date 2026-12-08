"""Walker-Delta dự phòng: quỹ đạo tròn Kepler, không cần satgenpy/ephem.

Cùng định dạng `TopologyData` với `hypatia_loader`. Bỏ qua nhiễu J2 và độ dẹt khi
lan truyền (sai khác vài km so với SGP4 trong 10 phút, không đáng kể cho định tuyến).
Trái Đất quay quanh trục z với GMST tại epoch 2000-01-01 00:00 UT (giống TLE của satgenpy).
"""
from __future__ import annotations

import math

import numpy as np

from topology.common import (
    BUNDLED_GS_DIR, EARTH_RADIUS_M, EARTH_ROT_RAD_S, GS_FILES, TopologyData, cache_path,
    geodetic_to_ecef, mean_motion_rad_s, plus_grid_pairs, read_gs_basic, time_grid,
    walker_elements,
)

# GMST lúc 2000-01-01 00:00 UT (JD 2451544.5): 280.46061837 + 360.98564736629 * (-0.5)
GMST_EPOCH_DEG = 280.46061837 - 0.5 * 360.98564736629


def bundled_gs_file(cfg: dict):
    name = cfg["constellation"]["ground_stations"]
    if name not in GS_FILES:
        raise ValueError(f"Danh sách trạm mặt đất không hỗ trợ: {name}")
    return BUNDLED_GS_DIR / f"ground_stations_{name}.basic.txt"


def sat_positions_ecef(c: dict, times: np.ndarray) -> np.ndarray:
    """Vị trí ECEF (T, N, 3) của chòm sao Walker quỹ đạo tròn."""
    raan_deg, ma_deg = walker_elements(c)
    r = EARTH_RADIUS_M + float(c["altitude_km"]) * 1000.0
    n = mean_motion_rad_s(float(c["altitude_km"]))
    inc = math.radians(float(c["inclination_deg"]))
    raan = np.radians(raan_deg)[None, :]
    u = np.radians(ma_deg)[None, :] + n * times[:, None]          # (T, N), ω = 0
    x = r * (np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * math.cos(inc))
    y = r * (np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * math.cos(inc))
    z = r * np.sin(u) * math.sin(inc) * np.ones_like(raan)
    theta = math.radians(GMST_EPOCH_DEG) + EARTH_ROT_RAD_S * times[:, None]
    xe = np.cos(theta) * x + np.sin(theta) * y
    ye = -np.sin(theta) * x + np.cos(theta) * y
    return np.stack([xe, ye, z], axis=-1)


def generate(cfg: dict) -> TopologyData:
    c = cfg["constellation"]
    if c.get("isl", "plus_grid") != "plus_grid":
        raise ValueError(f"Chỉ hỗ trợ ISL plus_grid, nhận: {c.get('isl')}")
    p_n, s_n = int(c["num_planes"]), int(c["sats_per_plane"])
    times = time_grid(cfg)
    gs = read_gs_basic(bundled_gs_file(cfg))
    latlon = np.array([[lat, lon] for _, lat, lon, _ in gs])
    ele = np.array([e for *_, e in gs])
    pairs = np.unique(plus_grid_pairs(p_n, s_n, int(c.get("isl_shift", 0))), axis=0)
    return TopologyData(
        times_s=times, sat_pos_m=sat_positions_ecef(c, times), isl_pairs=pairs,
        gs_names=[name for name, *_ in gs], gs_latlon_deg=latlon,
        gs_pos_m=geodetic_to_ecef(latlon[:, 0], latlon[:, 1], ele),
        num_planes=p_n, sats_per_plane=s_n, source="walker_fallback",
        meta={"epoch": "2000-01-01T00:00:00", "gmst_epoch_deg": GMST_EPOCH_DEG},
    )


def load(cfg: dict, use_cache: bool = True) -> TopologyData:
    path = cache_path(cfg, "walker_fallback")
    if use_cache and path.exists():
        return TopologyData.load(path)
    topo = generate(cfg)
    if use_cache:
        topo.save(path)
    return topo
