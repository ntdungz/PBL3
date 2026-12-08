"""Kiểu dữ liệu topo dùng chung cho hai nguồn (satgenpy và walker_fallback) + hình học.

Cả hai nguồn trả về `TopologyData`: vị trí ECEF của mọi vệ tinh tại mỗi khe,
danh sách cặp ISL (+Grid) và tọa độ trạm mặt đất.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# WGS72, cùng giá trị satgenpy dùng (distance_tools.geodetic2cartesian)
EARTH_RADIUS_M: float = 6378135.0
EARTH_FLATTENING: float = 1.0 / 298.26
MU_EARTH_M3_S2: float = 3.986004418e14
EARTH_ROT_RAD_S: float = 7.2921158553e-5
SPEED_OF_LIGHT_M_S: float = 299792458.0

TOPOLOGY_DIR = Path(__file__).resolve().parent
CACHE_DIR = TOPOLOGY_DIR / "generated"
BUNDLED_GS_DIR = TOPOLOGY_DIR / "data"

# Tăng khi đổi cách sinh dữ liệu để vô hiệu cache cũ.
FORMAT_VERSION = 2


@dataclass
class TopologyData:
    """Topo theo thời gian. Chỉ số vệ tinh = plane * sats_per_plane + slot_in_plane."""

    times_s: np.ndarray            # (T,) thời điểm đầu mỗi khe
    sat_pos_m: np.ndarray          # (T, N, 3) ECEF (m)
    isl_pairs: np.ndarray          # (E, 2) int, a < b, +Grid
    gs_names: list[str]            # tên thành phố (dùng với gs_node())
    gs_latlon_deg: np.ndarray      # (G, 2)
    gs_pos_m: np.ndarray           # (G, 3) ECEF (m)
    num_planes: int
    sats_per_plane: int
    source: str
    meta: dict = field(default_factory=dict)

    @property
    def num_sats(self) -> int:
        return int(self.sat_pos_m.shape[1])

    @property
    def num_slots(self) -> int:
        return int(self.sat_pos_m.shape[0])

    @property
    def num_gs(self) -> int:
        return len(self.gs_names)

    def plane_of(self, sat: int) -> int:
        return sat // self.sats_per_plane

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            times_s=self.times_s, sat_pos_m=self.sat_pos_m, isl_pairs=self.isl_pairs,
            gs_names=np.array(self.gs_names, dtype=object), gs_latlon_deg=self.gs_latlon_deg,
            gs_pos_m=self.gs_pos_m,
            header=np.array(json.dumps({
                "num_planes": self.num_planes, "sats_per_plane": self.sats_per_plane,
                "source": self.source, "meta": self.meta,
            })),
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "TopologyData":
        with np.load(path, allow_pickle=True) as z:
            header = json.loads(str(z["header"]))
            return cls(
                times_s=z["times_s"], sat_pos_m=z["sat_pos_m"], isl_pairs=z["isl_pairs"],
                gs_names=[str(s) for s in z["gs_names"]], gs_latlon_deg=z["gs_latlon_deg"],
                gs_pos_m=z["gs_pos_m"], num_planes=header["num_planes"],
                sats_per_plane=header["sats_per_plane"], source=header["source"],
                meta=header.get("meta", {}),
            )


# ---------------------------------------------------------------- cấu hình → thời gian, hash

def time_grid(cfg: dict) -> np.ndarray:
    """Thời điểm đầu các khe: 0, dt, ..., < duration."""
    dt = float(cfg["sim"]["dt_s"])
    n = int(round(float(cfg["sim"]["duration_s"]) / dt))
    return np.arange(n, dtype=float) * dt


POSITION_KEYS = ("num_planes", "sats_per_plane", "altitude_km", "inclination_deg",
                 "phase_offset", "raan_spread_deg", "isl", "isl_shift", "ground_stations")


def cache_key(cfg: dict, source: str) -> str:
    """Hash các khóa ảnh hưởng tới vị trí / ISL / GS (không gồm ngưỡng góc ngẩng, tầm ISL...)."""
    c = cfg["constellation"]
    payload = {
        "v": FORMAT_VERSION, "source": source,
        "constellation": {k: c.get(k) for k in POSITION_KEYS},
        "dt_s": float(cfg["sim"]["dt_s"]), "duration_s": float(cfg["sim"]["duration_s"]),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def cache_path(cfg: dict, source: str) -> Path:
    return CACHE_DIR / f"{source}_{cache_key(cfg, source)}.npz"


# ---------------------------------------------------------------- chòm sao Walker

def mean_motion_rad_s(altitude_km: float) -> float:
    a = EARTH_RADIUS_M + altitude_km * 1000.0
    return math.sqrt(MU_EARTH_M3_S2 / a ** 3)


def walker_elements(c: dict) -> tuple[np.ndarray, np.ndarray]:
    """(RAAN_deg, mean_anomaly_deg) cho mỗi vệ tinh, Walker i:T/P/F.

    RAAN mặt phẳng p = p * raan_spread / P (360 = Walker-Delta, 180 = Walker-Star kiểu Iridium);
    dị thường trung bình = j * 360/S + p * F * 360/T.
    """
    p_n, s_n = int(c["num_planes"]), int(c["sats_per_plane"])
    total = p_n * s_n
    spread = float(c.get("raan_spread_deg", 360.0))
    f = float(c.get("phase_offset", 0))
    raan = np.empty(total)
    ma = np.empty(total)
    for p in range(p_n):
        for j in range(s_n):
            k = p * s_n + j
            raan[k] = p * spread / p_n
            ma[k] = (j * 360.0 / s_n + p * f * 360.0 / total) % 360.0
    return raan, ma


def plus_grid_pairs(num_planes: int, sats_per_plane: int, isl_shift: int = 0) -> np.ndarray:
    """ISL +Grid, cùng thuật toán satgen.generate_plus_grid_isls (dùng cho fallback)."""
    if num_planes < 3 or sats_per_plane < 3:
        raise ValueError("+Grid cần ít nhất 3 mặt phẳng và 3 vệ tinh mỗi mặt phẳng")
    pairs = []
    for i in range(num_planes):
        for j in range(sats_per_plane):
            sat = i * sats_per_plane + j
            same = i * sats_per_plane + (j + 1) % sats_per_plane
            adj = ((i + 1) % num_planes) * sats_per_plane + (j + isl_shift) % sats_per_plane
            pairs.append((min(sat, same), max(sat, same)))
            pairs.append((min(sat, adj), max(sat, adj)))
    return np.array(pairs, dtype=np.int64)


# ---------------------------------------------------------------- trạm mặt đất

GS_FILES = {
    "top_100": "ground_stations_cities_sorted_by_estimated_2025_pop_top_100.basic.txt",
}


def read_gs_basic(path: Path) -> list[tuple[str, float, float, float]]:
    """Đọc file GS 'basic' của Hypatia: gid,name,lat,lon,elevation_m."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _, name, lat, lon, ele = line.split(",")
        out.append((name, float(lat), float(lon), float(ele)))
    return out


def geodetic_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, ele_m: np.ndarray) -> np.ndarray:
    """WGS72 geodetic → ECEF, cùng công thức satgen.geodetic2cartesian (vector hóa)."""
    a, f = EARTH_RADIUS_M, EARTH_FLATTENING
    e2 = 2.0 * f - f * f
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    v = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    x = (v + ele_m) * np.cos(lat) * np.cos(lon)
    y = (v + ele_m) * np.cos(lat) * np.sin(lon)
    z = (v * (1.0 - e2) + ele_m) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


# ---------------------------------------------------------------- hình học liên kết

def gs_up_vectors(gs_latlon_deg: np.ndarray) -> np.ndarray:
    """Pháp tuyến ellipsoid (hướng 'lên') tại mỗi trạm, (G, 3)."""
    lat = np.radians(gs_latlon_deg[:, 0])
    lon = np.radians(gs_latlon_deg[:, 1])
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def elevation_and_range(gs_pos: np.ndarray, gs_up: np.ndarray,
                        sat_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Góc ngẩng (độ) và khoảng cách (m) từ mỗi trạm tới mỗi vệ tinh, (G, N)."""
    diff = sat_pos[None, :, :] - gs_pos[:, None, :]
    rng = np.linalg.norm(diff, axis=-1)
    sin_el = np.einsum("gnk,gk->gn", diff, gs_up) / rng
    return np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0))), rng


def segment_min_radius(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Khoảng cách nhỏ nhất từ tâm Trái Đất tới đoạn p1-p2 (để kiểm tra tầm nhìn ISL)."""
    d = p2 - p1
    dd = np.einsum("...k,...k->...", d, d)
    s = np.clip(-np.einsum("...k,...k->...", p1, d) / np.where(dd > 0, dd, 1.0), 0.0, 1.0)
    closest = p1 + s[..., None] * d
    return np.linalg.norm(closest, axis=-1)
