"""Sinh topo bằng satgenpy của Hypatia: TLE Walker → ephem → vị trí ECEF mỗi khe.

- TLE: cùng định dạng `satgen.generate_tles_from_scratch_manual`, nhưng pha Walker-Delta
  theo `phase_offset` (F) và `raan_spread_deg` trong config (hàm gốc chỉ hỗ trợ
  `phase_diff` true/false và trải RAAN 360°). Đọc lại bằng `satgen.read_tles`.
- ISL: `satgen.generate_plus_grid_isls` → `satgen.read_isls`.
- Trạm mặt đất: danh sách `top_100` của Hypatia, `satgen.read_ground_stations_basic`.
- Vị trí: lan truyền chính các dòng TLE đó bằng SGP4 (thư viện `sgp4`, cũng là bộ lan truyền
  ephem dùng bên trong), rồi xoay TEME → ECEF theo GMST (IAU-82). Kiểm chứng: khoảng cách
  trạm–vệ tinh và vệ tinh–vệ tinh khớp `satgen.distance_m_*` tới < 0,1 km. (Đổi
  (sublat, sublong, elevation) của ephem sang ECEF cho sai số tới ~18 km nên không dùng.)
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from topology.common import (
    GS_FILES, TopologyData, cache_path, mean_motion_rad_s, time_grid, walker_elements,
)

ECCENTRICITY = 0.0000001       # pyephem không cho e = 0 (giống Hypatia)
ARG_OF_PERIGEE_DEG = 0.0


def _import_satgen(cfg: dict):
    try:
        import satgen  # noqa: F401
    except ImportError:
        import sys
        sys.path.append(str(Path(cfg["constellation"]["satgenpy_path"]).expanduser()))
        import satgen  # noqa: F401
    return satgen


def _tle_checksum(line68: str) -> int:
    s = 0
    for ch in line68:
        if ch.isdigit():
            s += int(ch)
        elif ch == "-":
            s += 1
    return s % 10


def write_walker_tles(path: Path, c: dict) -> None:
    """Ghi file TLE theo định dạng satgenpy (epoch 2000-01-01 00:00:00)."""
    p_n, s_n = int(c["num_planes"]), int(c["sats_per_plane"])
    raan, ma = walker_elements(c)
    rev_per_day = mean_motion_rad_s(float(c["altitude_km"])) * 86400.0 / (2.0 * math.pi)
    inc = float(c["inclination_deg"])
    lines = [f"{p_n} {s_n}"]
    for k in range(p_n * s_n):
        l1 = "1 %05dU 00000ABC 00001.00000000  .00000000  00000-0  00000+0 0    0" % (k + 1)
        l2 = "2 %05d %s %s %s %s %s %s    0" % (
            k + 1,
            ("%3.4f" % inc).rjust(8),
            ("%3.4f" % raan[k]).rjust(8),
            ("%0.7f" % ECCENTRICITY)[2:],
            ("%3.4f" % ARG_OF_PERIGEE_DEG).rjust(8),
            ("%3.4f" % ma[k]).rjust(8),
            ("%2.8f" % rev_per_day).rjust(11),
        )
        lines += [f"PBL3 {k}", l1 + str(_tle_checksum(l1)), l2 + str(_tle_checksum(l2))]
    path.write_text("\n".join(lines) + "\n")


def gmst_rad(jd_ut1: np.ndarray) -> np.ndarray:
    """GMST (IAU-82, rad) — cùng công thức sgp4 dùng cho TEME."""
    tut1 = (jd_ut1 - 2451545.0) / 36525.0
    g = (67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * tut1
         + 0.093104 * tut1 ** 2 - 6.2e-6 * tut1 ** 3)
    return np.radians((g % 86400.0) / 240.0)


def propagate_tles_ecef(tle_lines: list[tuple[str, str]], times_s: np.ndarray) -> np.ndarray:
    """SGP4 từ epoch 2000-01-01 00:00:00 UTC → vị trí ECEF (T, N, 3) mét."""
    from sgp4.api import Satrec, SatrecArray, jday

    arr = SatrecArray([Satrec.twoline2rv(l1, l2) for l1, l2 in tle_lines])
    jd0, fr0 = jday(2000, 1, 1, 0, 0, 0)
    err, r_km, _ = arr.sgp4(np.full(len(times_s), jd0), fr0 + times_s / 86400.0)
    if np.any(err):
        raise RuntimeError(f"SGP4 lỗi (mã {int(err.max())})")
    th = gmst_rad(jd0 + fr0 + times_s / 86400.0)[None, :]
    x, y, z = r_km[..., 0] * 1e3, r_km[..., 1] * 1e3, r_km[..., 2] * 1e3
    ecef = np.stack([np.cos(th) * x + np.sin(th) * y, -np.sin(th) * x + np.cos(th) * y, z], axis=-1)
    return ecef.transpose(1, 0, 2)


def hypatia_gs_file(cfg: dict) -> Path:
    name = cfg["constellation"]["ground_stations"]
    if name not in GS_FILES:
        raise ValueError(f"Danh sách trạm mặt đất không hỗ trợ: {name}")
    root = Path(cfg["constellation"]["satgenpy_path"]).expanduser().parent
    return root / "paper" / "satellite_networks_state" / "input_data" / GS_FILES[name]


def generate(cfg: dict) -> TopologyData:
    """Sinh topo mới bằng satgenpy (không dùng cache)."""
    satgen = _import_satgen(cfg)

    c = cfg["constellation"]
    if c.get("isl", "plus_grid") != "plus_grid":
        raise ValueError(f"Chỉ hỗ trợ ISL plus_grid, nhận: {c.get('isl')}")
    p_n, s_n = int(c["num_planes"]), int(c["sats_per_plane"])
    times = time_grid(cfg)

    with tempfile.TemporaryDirectory() as tmp:
        tle_file = Path(tmp) / "tles.txt"
        write_walker_tles(tle_file, c)
        tles = satgen.read_tles(str(tle_file))        # kiểm tra định dạng / epoch như Hypatia
        raw = tle_file.read_text().splitlines()[1:]
        tle_lines = [(raw[3 * i + 1], raw[3 * i + 2]) for i in range(len(raw) // 3)]
        isl_file = Path(tmp) / "isls.txt"
        satgen.generate_plus_grid_isls(str(isl_file), p_n, s_n,
                                       isl_shift=int(c.get("isl_shift", 0)), idx_offset=0)
        isls = satgen.read_isls(str(isl_file), p_n * s_n)

    if len(tles["satellites"]) != p_n * s_n:
        raise RuntimeError("Số vệ tinh đọc từ TLE không khớp cấu hình")
    pos = propagate_tles_ecef(tle_lines, times)

    gs = satgen.read_ground_stations_basic(str(hypatia_gs_file(cfg)))
    names = [g["name"] for g in gs]
    latlon = np.array([[float(g["latitude_degrees_str"]), float(g["longitude_degrees_str"])]
                       for g in gs])
    gs_pos = np.array([satgen.geodetic2cartesian(lat, lon, g["elevation_m_float"])
                       for (lat, lon), g in zip(latlon, gs)])

    return TopologyData(
        times_s=times, sat_pos_m=pos,
        isl_pairs=np.array(sorted(isls), dtype=np.int64),
        gs_names=names, gs_latlon_deg=latlon, gs_pos_m=gs_pos,
        num_planes=p_n, sats_per_plane=s_n, source="satgenpy",
        meta={"epoch": "2000-01-01T00:00:00", "tle_rev_per_day":
              mean_motion_rad_s(float(c["altitude_km"])) * 86400.0 / (2.0 * math.pi)},
    )


def load(cfg: dict, use_cache: bool = True) -> TopologyData:
    """Đọc cache `topology/generated/satgenpy_<hash>.npz` nếu có, không thì sinh và lưu."""
    path = cache_path(cfg, "satgenpy")
    if use_cache and path.exists():
        return TopologyData.load(path)
    topo = generate(cfg)
    if use_cache:
        topo.save(path)
    return topo
