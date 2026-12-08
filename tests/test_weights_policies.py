"""Test chuẩn hóa trọng số, FixedWeights và RuleBasedWeights (luật Reflection của STR-Agent)."""
from __future__ import annotations

import math

import pytest

from core.types import SERVICE_TYPES, WEIGHT_KEYS
from tests.fake_net import load_cfg
from weights.base import check_weights, default_weights, fill_missing, normalize_one, normalize_weights
from weights.fixed import FixedWeights
from weights.rule_based import RuleBasedWeights

INFO_KEYS = {"latency_ms", "fallback", "reasoning", "retrieved_ids"}


def same(a: dict, b: dict) -> bool:
    """So sánh Weights lồng nhau với sai số nhỏ."""
    return set(a) == set(b) and all(a[s] == pytest.approx(b[s]) for s in a)


@pytest.fixture
def cfg() -> dict:
    return load_cfg()


# ---------------------------------------------------------------- normalize / check
@pytest.mark.parametrize("raw", [
    {"delay": 1.0, "congestion": 0.0, "energy": 0.0},
    {"delay": 5.0, "congestion": 3.0, "energy": 2.0},
    {"delay": 0.9, "congestion": 0.9, "energy": 0.05},
    {"delay": -1.0, "congestion": float("nan"), "energy": 0.0},
    {"delay": 100.0, "congestion": 0.5, "energy": 0.5},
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
    out = normalize_one({"delay": 6, "congestion": 3, "energy": 1}, 0.05, 0.9)
    assert out["delay"] > out["congestion"] > out["energy"]
    assert out == pytest.approx({"delay": 0.6, "congestion": 0.3, "energy": 0.1})


def test_normalize_tight_upper_bound() -> None:
    out = normalize_one({"delay": 1, "congestion": 0, "energy": 0}, 0.05, 0.5)
    assert out["delay"] == pytest.approx(0.5) and sum(out.values()) == pytest.approx(1.0)


def test_normalize_infeasible_bounds() -> None:
    with pytest.raises(ValueError):
        normalize_one({"delay": 1}, 0.4, 0.9)


def test_normalize_fills_missing_service(cfg) -> None:
    out = normalize_weights({"delay_sensitive": {"delay": 1, "congestion": 1, "energy": 1}}, cfg)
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
    w["bandwidth_sensitive"]["energy"] = math.inf
    assert check_weights(w)
    w = default_weights(cfg)
    w["best_effort"] = {"delay": 0, "congestion": 0, "energy": 0}
    assert check_weights(w)


def test_fill_missing(cfg) -> None:
    w = fill_missing({"best_effort": {"delay": 0.5}}, cfg)
    assert w["best_effort"]["delay"] == 0.5
    assert w["best_effort"]["energy"] == cfg["weights"]["default"]["best_effort"]["energy"]
    assert fill_missing(None, cfg) == default_weights(cfg)


# ---------------------------------------------------------------- FixedWeights
def test_fixed_weights(cfg) -> None:
    w, info = FixedWeights(cfg).decide({}, [], [])
    assert same(w, default_weights(cfg))
    assert INFO_KEYS <= info.keys() and info["fallback"] is False


# ---------------------------------------------------------------- RuleBasedWeights
def record(ds_per_hop: float | None, bw_per_hop: float | None, n: int = 5) -> dict:
    metrics = {}
    for s, v in (("delay_sensitive", ds_per_hop), ("bandwidth_sensitive", bw_per_hop)):
        if v is not None:
            metrics[s] = {"n_flows": n, "delay_ms": v * 5, "per_hop_delay_ms": v, "loss_rate": 0.0,
                          "throughput_mbps": 1.0, "qos_violation_rate": 0.0}
    return {"t": 0.0, "state": {}, "weights": None, "metrics": metrics, "info": {}}


def test_rule_n_hot_min_scales(cfg) -> None:
    r = RuleBasedWeights(cfg)
    assert r.total_sats == 66
    assert r.n_hot_min == round(0.032 * 66) == 2
    assert RuleBasedWeights(cfg, n_sats=1584).n_hot_min == 51   # 0.032 × 1584 ≈ 50,7
    assert RuleBasedWeights(cfg, n_sats=10).n_hot_min == 1      # tối thiểu 1


def test_rule_not_congested_keeps_default(cfg) -> None:
    r = RuleBasedWeights(cfg)
    state = {"queue_mean": cfg["rule_based"]["q_hot"] - 0.01, "n_hot_sats": r.n_hot_min - 1}
    w, info = r.decide(state, [], [record(10.0, 5.0)])
    assert same(w, default_weights(cfg))
    assert info["congested"] is False and info["switched"] is False
    assert INFO_KEYS <= info.keys() and info["fallback"] is False and info["reasoning"]


@pytest.mark.parametrize("state", [
    {"queue_mean": 5.0, "n_hot_sats": 0},          # đúng ngưỡng q_hot
    {"queue_mean": 0.0, "n_hot_sats": 2},          # đúng ngưỡng n_hot_min
])
def test_rule_switches_when_bw_faster(cfg, state) -> None:
    w, info = RuleBasedWeights(cfg).decide(state, [], [record(10.0, 5.0)])
    d = default_weights(cfg)
    assert info["congested"] and info["switched"]
    assert w["delay_sensitive"] == pytest.approx(d["bandwidth_sensitive"])
    assert w["bandwidth_sensitive"] == pytest.approx(d["bandwidth_sensitive"])
    assert w["best_effort"] == pytest.approx(d["best_effort"])
    assert "bandwidth_sensitive" in info["reasoning"]


def test_rule_congested_but_ds_faster(cfg) -> None:
    w, info = RuleBasedWeights(cfg).decide({"queue_mean": 9.0, "n_hot_sats": 9}, [], [record(4.0, 5.0)])
    assert info["congested"] and not info["switched"]
    assert same(w, default_weights(cfg))


def test_rule_needs_both_services(cfg) -> None:
    state = {"queue_mean": 9.0, "n_hot_sats": 9}
    for hist in ([], [record(10.0, None)], [record(None, 5.0)]):
        _, info = RuleBasedWeights(cfg).decide(state, [], hist)
        assert info["congested"] and not info["switched"]


def test_rule_history_window(cfg) -> None:
    """Chỉ xét `history_epochs` bản ghi cuối; trung bình gộp theo n_flows."""
    state = {"queue_mean": 9.0, "n_hot_sats": 0}
    win = cfg["rule_based"]["history_epochs"]
    old = [record(100.0, 1.0)]                      # nằm ngoài cửa sổ, nếu tính sẽ đổi
    recent = [record(4.0, 5.0)] * win
    _, info = RuleBasedWeights(cfg).decide(state, [], old + recent)
    assert not info["switched"]
    # gộp theo n_flows: ds = (10·1 + 1·9)/10 = 1.9, bw = (9·1 + 3·9)/10 = 3.6 → không đổi
    hist = [record(10.0, 9.0, n=1), record(1.0, 3.0, n=9)]
    _, info = RuleBasedWeights(cfg).decide(state, [], hist)
    assert not info["switched"]
    # ngược lại: ds = (1·1 + 10·9)/10 = 9.1, bw = (3·1 + 9·9)/10 = 8.4 → đổi
    hist = [record(1.0, 3.0, n=1), record(10.0, 9.0, n=9)]
    _, info = RuleBasedWeights(cfg).decide(state, [], hist)
    assert info["switched"]
