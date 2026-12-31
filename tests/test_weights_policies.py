"""Test chuẩn hóa trọng số và FixedWeights (trọng số fallback)."""
from __future__ import annotations

import math

import pytest

from core.types import SERVICE_TYPES, WEIGHT_KEYS
from tests.fake_net import load_cfg
from weights.base import check_weights, default_weights, fill_missing, normalize_one, normalize_weights
from weights.fixed import FixedWeights

INFO_KEYS = {"latency_ms", "fallback", "reasoning", "retrieved_ids"}


def same(a: dict, b: dict) -> bool:
    """So sánh Weights lồng nhau với sai số nhỏ."""
    return set(a) == set(b) and all(a[s] == pytest.approx(b[s]) for s in a)


@pytest.fixture
def cfg() -> dict:
    return load_cfg()


# ---------------------------------------------------------------- normalize / check
@pytest.mark.parametrize("raw", [
    {"delay": 1.0, "congestion": 0.0},
    {"delay": 5.0, "congestion": 3.0},
    {"delay": 0.9, "congestion": 0.9},
    {"delay": -1.0, "congestion": float("nan")},
    {"delay": 100.0, "congestion": 0.5},
])
def test_normalize_bounds_and_sum(cfg, raw) -> None:
    lo, hi = cfg["weights"]["w_min"], cfg["weights"]["w_max"]
    out = normalize_one(raw, lo, hi)
    assert set(out) == set(WEIGHT_KEYS)
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(lo - 1e-9 <= v <= hi + 1e-9 for v in out.values())


def test_normalize_keeps_valid_weights(cfg) -> None:
    w = default_weights(cfg)
    assert same(normalize_weights(w, cfg), w)


def test_normalize_preserves_order(cfg) -> None:
    out = normalize_one({"delay": 6, "congestion": 4}, 0.1, 0.9)
    assert out["delay"] > out["congestion"]
    assert out == pytest.approx({"delay": 0.6, "congestion": 0.4})


def test_normalize_tight_upper_bound() -> None:
    out = normalize_one({"delay": 1, "congestion": 0}, 0.1, 0.5)
    assert out["delay"] == pytest.approx(0.5) and sum(out.values()) == pytest.approx(1.0)


def test_normalize_infeasible_bounds() -> None:
    with pytest.raises(ValueError):
        normalize_one({"delay": 1}, 0.6, 0.9)


def test_normalize_fills_missing_service(cfg) -> None:
    out = normalize_weights({"delay_sensitive": {"delay": 1, "congestion": 1}}, cfg)
    assert set(out) == set(SERVICE_TYPES)
    assert out["best_effort"] == pytest.approx(cfg["weights"]["default"]["best_effort"])


def test_check_weights(cfg) -> None:
    assert check_weights(default_weights(cfg)) == []
    assert check_weights("x") != []
    w = default_weights(cfg)
    del w["best_effort"]
    assert any("best_effort" in e for e in check_weights(w))
    w = default_weights(cfg)
    w["delay_sensitive"]["delay"] = "cao"
    assert any("delay_sensitive.delay" in e for e in check_weights(w))
    w = default_weights(cfg)
    w["bandwidth_sensitive"]["congestion"] = math.inf
    assert check_weights(w)
    w = default_weights(cfg)
    w["best_effort"] = {"delay": 0, "congestion": 0}
    assert check_weights(w)


def test_fill_missing(cfg) -> None:
    w = fill_missing({"best_effort": {"delay": 0.5}}, cfg)
    assert w["best_effort"]["delay"] == 0.5
    assert w["best_effort"]["congestion"] == cfg["weights"]["default"]["best_effort"]["congestion"]
    assert fill_missing(None, cfg) == default_weights(cfg)


# ---------------------------------------------------------------- FixedWeights
def test_fixed_weights(cfg) -> None:
    w, info = FixedWeights(cfg).decide({}, [], [])
    assert same(w, default_weights(cfg))
    assert INFO_KEYS <= info.keys() and info["fallback"] is False
