"""Topo: hai nguồn (satgenpy, walker_fallback) cùng định dạng, +Grid, cache, khớp satgenpy."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

import topology.common as common
from sim.config import load_config
from topology import TopologyData, load_topology
from topology.common import EARTH_RADIUS_M, plus_grid_pairs, walker_elements

SHORT = {"sim": {"duration_s": 120}}


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(overrides=SHORT)


@pytest.fixture(scope="module")
def topo_sat(cfg) -> TopologyData:
    return load_topology(cfg)


@pytest.fixture(scope="module")
def topo_fb(cfg) -> TopologyData:
    return load_topology(load_config(overrides={**SHORT, "constellation": {"source": "walker_fallback"}}))


def test_shapes_and_same_format(topo_sat, topo_fb, cfg) -> None:
    n = cfg["constellation"]["num_planes"] * cfg["constellation"]["sats_per_plane"]
    for topo in (topo_sat, topo_fb):
        assert topo.sat_pos_m.shape == (120, n, 3)
        assert topo.times_s.shape == (120,)
        assert topo.gs_pos_m.shape == (topo.num_gs, 3)
        assert topo.num_gs == 100
        assert topo.isl_pairs.dtype.kind == "i"
    assert topo_sat.gs_names == topo_fb.gs_names
    np.testing.assert_array_equal(topo_sat.isl_pairs, topo_fb.isl_pairs)
    np.testing.assert_allclose(topo_sat.gs_pos_m, topo_fb.gs_pos_m, atol=1e-3)


def test_plus_grid_isl_count(topo_sat, cfg) -> None:
    p, s = cfg["constellation"]["num_planes"], cfg["constellation"]["sats_per_plane"]
    pairs = topo_sat.isl_pairs
    assert len(pairs) == 2 * p * s                       # +Grid: 2 ISL / vệ tinh (mỗi ISL đếm 1 lần)
    assert len({tuple(x) for x in pairs}) == len(pairs)
    assert np.all(pairs[:, 0] < pairs[:, 1])
    deg = np.bincount(pairs.ravel(), minlength=p * s)
    assert np.all(deg == 4)                              # 2 cùng mặt phẳng + 2 mặt phẳng kề
    np.testing.assert_array_equal(np.unique(plus_grid_pairs(p, s), axis=0), pairs)


def test_altitude(topo_sat, topo_fb, cfg) -> None:
    alt = cfg["constellation"]["altitude_km"]
    for topo in (topo_sat, topo_fb):
        r = np.linalg.norm(topo.sat_pos_m, axis=-1)
        assert np.all(np.abs((r - EARTH_RADIUS_M) / 1e3 - alt) < 15)


def test_sources_agree(topo_sat, topo_fb) -> None:
    """SGP4 (satgenpy TLE) và Kepler tròn lệch nhau vài chục km, không hơn."""
    d = np.linalg.norm(topo_sat.sat_pos_m - topo_fb.sat_pos_m, axis=-1)
    assert d.max() < 50e3


def test_walker_phasing() -> None:
    c = {"num_planes": 6, "sats_per_plane": 11, "phase_offset": 1, "raan_spread_deg": 180}
    raan, ma = walker_elements(c)
    assert raan[11] == pytest.approx(30.0)
    assert ma[11] - ma[0] == pytest.approx(360.0 / 66)
    assert ma[1] - ma[0] == pytest.approx(360.0 / 11)


def test_cache_roundtrip(cfg, monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(common, "CACHE_DIR", Path(d))
        small = load_config(overrides={"sim": {"duration_s": 5},
                                       "constellation": {"source": "walker_fallback"}})
        a = load_topology(small)
        files = list(Path(d).glob("*.npz"))
        assert len(files) == 1
        b = load_topology(small)
        np.testing.assert_array_equal(a.sat_pos_m, b.sat_pos_m)
        assert a.gs_names == b.gs_names and b.num_planes == 6
        # đổi khóa ảnh hưởng vị trí ⇒ file cache khác
        load_topology(load_config(overrides={"sim": {"duration_s": 5},
                                             "constellation": {"source": "walker_fallback",
                                                               "altitude_km": 800}}))
        assert len(list(Path(d).glob("*.npz"))) == 2


def test_matches_satgenpy_distances(topo_sat, cfg) -> None:
    """Khoảng cách từ ECEF khớp satgen.distance_m_* (ephem) tới < 0,5 km."""
    satgen = pytest.importorskip("satgen")
    import ephem
    from topology.hypatia_loader import hypatia_gs_file, write_walker_tles

    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "tles.txt"
        write_walker_tles(f, cfg["constellation"])
        sats = satgen.read_tles(str(f))["satellites"]
    gs = satgen.read_ground_stations_basic(str(hypatia_gs_file(cfg)))
    epoch = "2000/01/01 00:00:00"
    for k in (0, 77, 119):
        date = str(ephem.Date(ephem.Date(epoch) + k / 86400.0))
        for n in (0, 23, 65):
            for g in (0, 42, 99):
                ref = satgen.distance_m_ground_station_to_satellite(gs[g], sats[n], epoch, date)
                ours = np.linalg.norm(topo_sat.sat_pos_m[k, n] - topo_sat.gs_pos_m[g])
                assert abs(ours - ref) < 500.0
        ref = satgen.distance_m_between_satellites(sats[3], sats[4], epoch, date)
        assert abs(np.linalg.norm(topo_sat.sat_pos_m[k, 3] - topo_sat.sat_pos_m[k, 4]) - ref) < 500.0


def test_bad_source_raises(cfg) -> None:
    bad = load_config(overrides={"constellation": {"source": "nope"}})
    with pytest.raises(ValueError):
        load_topology(bad)


def test_orbital_period_sane(cfg) -> None:
    n = common.mean_motion_rad_s(cfg["constellation"]["altitude_km"])
    period_min = 2 * math.pi / n / 60
    assert 99 < period_min < 102                       # Iridium ~100,4 phút
