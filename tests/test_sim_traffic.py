"""Sinh lưu lượng: tái lập theo seed, tỉ lệ dịch vụ, vùng nóng, tỉ lệ đến."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from core.types import SERVICE_TYPES
from sim.config import load_config
from sim.traffic import generate_flows

CITIES = [f"C{i}" for i in range(20)]


def _cfg(**traffic) -> dict:
    return load_config(overrides={"traffic": traffic})


def test_same_seed_same_flows() -> None:
    cfg = _cfg()
    a = generate_flows(cfg, CITIES, seed=7)
    b = generate_flows(cfg, CITIES, seed=7)
    assert a == b and len(a) > 0
    c = generate_flows(cfg, CITIES, seed=8)
    assert a != c


def test_seed_defaults_to_config() -> None:
    cfg = _cfg()
    assert generate_flows(cfg, CITIES) == generate_flows(cfg, CITIES, seed=cfg["seed"])


def test_flow_fields_and_constraints() -> None:
    cfg = _cfg()
    flows = generate_flows(cfg, CITIES, seed=1)
    dur = cfg["sim"]["duration_s"]
    for i, f in enumerate(flows):
        assert f.id == i
        assert 0 <= f.start_t < dur
        assert f.request.src != f.request.dst
        assert f.request.src in CITIES and f.request.dst in CITIES
        spec = cfg["traffic"]["services"][f.request.service]
        assert f.request.rate_mbps == spec["rate_mbps"]
        assert f.request.max_delay_ms == spec.get("max_delay_ms")
        assert f.size_mb >= spec["rate_mbps"] * cfg["sim"]["dt_s"]
    assert all(flows[i].start_t <= flows[i + 1].start_t for i in range(len(flows) - 1))


def test_arrival_rate_scales_with_load() -> None:
    n1 = len(generate_flows(_cfg(load_scale=1.0), CITIES, seed=3))
    n2 = len(generate_flows(_cfg(load_scale=2.0), CITIES, seed=3))
    cfg = _cfg()
    expected = cfg["traffic"]["arrival_rate_per_s"] * cfg["sim"]["duration_s"]
    assert abs(n1 - expected) < 4 * np.sqrt(expected)
    assert 1.7 < n2 / n1 < 2.3


def test_service_mix() -> None:
    cfg = _cfg(arrival_rate_per_s=20.0)
    flows = generate_flows(cfg, CITIES, seed=5)
    cnt = Counter(f.request.service for f in flows)
    for s in SERVICE_TYPES:
        assert cnt[s] / len(flows) == pytest.approx(cfg["traffic"]["service_mix"][s], abs=0.03)


def test_mean_size_per_service() -> None:
    cfg = _cfg(arrival_rate_per_s=20.0)
    flows = generate_flows(cfg, CITIES, seed=5)
    for s in SERVICE_TYPES:
        sizes = [f.size_mb for f in flows if f.request.service == s]
        assert np.mean(sizes) == pytest.approx(cfg["traffic"]["services"][s]["size_mb"], rel=0.15)


def test_hotspot_increases_city_share() -> None:
    cfg = _cfg(arrival_rate_per_s=10.0, hotspots=[{"city": "C3", "weight": 10}])
    flows = generate_flows(cfg, CITIES, seed=11)
    share = np.mean([("C3" in (f.request.src, f.request.dst)) for f in flows])
    base = np.mean([("C3" in (f.request.src, f.request.dst))
                    for f in generate_flows(_cfg(arrival_rate_per_s=10.0), CITIES, seed=11)])
    assert share > 3 * base


def test_hotspot_time_window() -> None:
    cfg = _cfg(arrival_rate_per_s=10.0,
               hotspots=[{"city": "C3", "weight": 20, "t_start": 0, "t_end": 300}])
    flows = generate_flows(cfg, CITIES, seed=2)
    early = np.mean([("C3" in (f.request.src, f.request.dst)) for f in flows if f.start_t < 300])
    late = np.mean([("C3" in (f.request.src, f.request.dst)) for f in flows if f.start_t >= 300])
    assert early > 3 * late


def test_unknown_hotspot_city_raises() -> None:
    with pytest.raises(ValueError):
        generate_flows(_cfg(hotspots=[{"city": "Atlantis", "weight": 2}]), CITIES, seed=0)


def test_city_subset() -> None:
    flows = generate_flows(_cfg(cities=5), CITIES, seed=0)
    assert {f.request.src for f in flows} | {f.request.dst for f in flows} <= set(CITIES[:5])
