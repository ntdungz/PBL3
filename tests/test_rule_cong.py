"""Test RuleCongWeights (GA-Rule-Cong): nghẽn ⇒ tăng congestion cho mọi dịch vụ."""
from __future__ import annotations

import pytest

from core.types import SERVICE_TYPES, WEIGHT_KEYS
from sim.config import deep_merge
from tests.fake_net import load_cfg
from weights.base import check_weights, default_weights, normalize_weights
from weights.rule_cong import RuleCongWeights

CALM = {"queue_mean": 0.0, "n_hot_sats": 0, "load_ratio": 0.2}


@pytest.fixture
def cfg() -> dict:
    return load_cfg()


def test_not_congested_returns_default(cfg) -> None:
    w, info = RuleCongWeights(cfg).decide(CALM, [], [])
    ref = normalize_weights(default_weights(cfg), cfg)
    for s in SERVICE_TYPES:
        assert w[s] == pytest.approx(ref[s])
    assert info["congested"] is False and info["fallback"] is False
    assert {"latency_ms", "reasoning", "retrieved_ids"} <= set(info)


@pytest.mark.parametrize("state", [
    {"queue_mean": 6.0, "n_hot_sats": 0},
    {"queue_mean": 0.0, "n_hot_sats": 5},
])
def test_congested_raises_congestion_for_all_services(cfg, state) -> None:
    w, info = RuleCongWeights(cfg).decide(state, [], [])
    ref = normalize_weights(default_weights(cfg), cfg)
    assert info["congested"] is True
    assert not check_weights(w)
    lo, hi = cfg["weights"]["w_min"], cfg["weights"]["w_max"]
    for s in SERVICE_TYPES:
        assert w[s]["congestion"] > ref[s]["congestion"]
        assert sum(w[s].values()) == pytest.approx(1.0)
        assert all(lo - 1e-9 <= w[s][k] <= hi + 1e-9 for k in WEIGHT_KEYS)
    # đúng công thức: mặc định + boost rồi chuẩn hóa
    d = default_weights(cfg)
    for s in SERVICE_TYPES:
        d[s]["congestion"] += cfg["rule_cong"]["congestion_boost"]
    exp = normalize_weights(d, cfg)
    for s in SERVICE_TYPES:
        assert w[s] == pytest.approx(exp[s])


def test_n_hot_threshold_from_constellation(cfg) -> None:
    p = RuleCongWeights(cfg)
    n_sat = cfg["constellation"]["num_planes"] * cfg["constellation"]["sats_per_plane"]
    assert p.n_hot_min == max(1, round(cfg["rule_cong"]["n_hot_ratio"] * n_sat))
    assert RuleCongWeights(cfg, n_sats=1584).n_hot_min > p.n_hot_min
    below = {"queue_mean": 0.0, "n_hot_sats": p.n_hot_min - 1}
    assert p.decide(below, [], [])[1]["congested"] is (p.n_hot_min - 1 >= p.n_hot_min)


def test_optional_load_ratio_trigger(cfg) -> None:
    hot = {"queue_mean": 0.0, "n_hot_sats": 0, "load_ratio": 0.95}
    assert RuleCongWeights(cfg).decide(hot, [], [])[1]["congested"] is False      # mặc định null
    c2 = deep_merge(cfg, {"rule_cong": {"load_ratio": 0.9}})
    assert RuleCongWeights(c2).decide(hot, [], [])[1]["congested"] is True
    assert RuleCongWeights(c2).decide(CALM, [], [])[1]["congested"] is False
