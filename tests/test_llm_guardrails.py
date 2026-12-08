"""llm/guardrails.py: parse_decision với đầu ra tốt và hỏng."""
from __future__ import annotations

import json

import pytest

from core.types import SERVICE_TYPES, WEIGHT_KEYS
from llm.guardrails import extract_json, n_priority_classes, parse_decision
from sim.config import load_config

GOOD_W = {"delay_sensitive": {"delay": 0.7, "congestion": 0.2, "energy": 0.1},
          "bandwidth_sensitive": {"delay": 0.2, "congestion": 0.6, "energy": 0.2},
          "best_effort": {"delay": 0.2, "congestion": 0.3, "energy": 0.5}}
GOOD_QP = {"delay_sensitive": 0, "bandwidth_sensitive": 1, "best_effort": 2}


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config(overrides={"queue": {"priority": {"n_classes": 3}}})


def _txt(**obj) -> str:
    return json.dumps(obj)


def _valid(w, cfg) -> None:
    lo, hi = cfg["weights"]["w_min"], cfg["weights"]["w_max"]
    for s in SERVICE_TYPES:
        assert abs(sum(w[s].values()) - 1) < 1e-9
        assert all(lo - 1e-9 <= w[s][k] <= hi + 1e-9 for k in WEIGHT_KEYS)


def test_good_with_priority(cfg) -> None:
    w, qp, errs = parse_decision(_txt(rationale="r", weights=GOOD_W, queue_priority=GOOD_QP), cfg)
    assert errs == [] and qp == GOOD_QP
    assert w["delay_sensitive"]["delay"] == pytest.approx(0.7)
    _valid(w, cfg)


def test_extra_text_and_code_fence(cfg) -> None:
    text = f"Suy nghĩ: nghẽn ở ISL {{không phải json}}.\n```json\n{_txt(weights=GOOD_W)}\n```\nXong."
    w, qp, errs = parse_decision(text, cfg)
    assert w is not None and qp is None and errs == []


def test_bare_weights_object(cfg) -> None:
    w, _, errs = parse_decision(json.dumps(GOOD_W), cfg)
    assert w is not None and errs == []


def test_unnormalized_values_are_projected(cfg) -> None:
    raw = {s: {"delay": 7, "congestion": 2, "energy": 0} for s in SERVICE_TYPES}
    w, _, errs = parse_decision(_txt(weights=raw), cfg)
    assert errs == []
    _valid(w, cfg)
    assert w["best_effort"]["energy"] == pytest.approx(cfg["weights"]["w_min"])


@pytest.mark.parametrize("text", [
    "",
    "không có json",
    '{"weights": {"delay_sensitive": {"delay": 0.7, "congestion"',            # cắt cụt
    _txt(rationale="quên weights"),
])
def test_no_weights_falls_back(cfg, text) -> None:
    w, qp, errs = parse_decision(text, cfg)
    assert w is None and qp is None and errs


def _mut(fn) -> dict:
    w = json.loads(json.dumps(GOOD_W))
    fn(w)
    return w


@pytest.mark.parametrize("weights", [
    _mut(lambda w: w["delay_sensitive"].update(latency=w["delay_sensitive"].pop("delay"))),  # sai tên khóa
    _mut(lambda w: w["best_effort"].update(energy=-0.5)),                                     # số âm
    _mut(lambda w: w.pop("bandwidth_sensitive")),                                             # thiếu dịch vụ
    _mut(lambda w: w["best_effort"].update(energy="0.5")),                                    # chuỗi
    _mut(lambda w: w["best_effort"].update(energy=True)),                                     # bool
    _mut(lambda w: w.update(video={"delay": 1, "congestion": 0, "energy": 0})),               # dịch vụ lạ
    _mut(lambda w: w["best_effort"].update(delay=0, congestion=0, energy=0)),                 # tổng 0
])
def test_bad_weights(cfg, weights) -> None:
    w, qp, errs = parse_decision(_txt(weights=weights, queue_priority=GOOD_QP), cfg)
    assert w is None and qp is None and errs


def test_nan_and_infinity(cfg) -> None:
    text = json.dumps({"weights": GOOD_W}).replace("0.5", "NaN", 1)
    assert parse_decision(text, cfg)[0] is None
    text = json.dumps({"weights": GOOD_W}).replace("0.5", "Infinity", 1)
    assert parse_decision(text, cfg)[0] is None


@pytest.mark.parametrize("qp", [
    {"delay_sensitive": 0, "bandwidth_sensitive": 1, "best_effort": 3},     # ngoài khoảng
    {"delay_sensitive": -1, "bandwidth_sensitive": 1, "best_effort": 2},
    {"delay_sensitive": 0.5, "bandwidth_sensitive": 1, "best_effort": 2},   # không nguyên
    {"delay_sensitive": "0", "bandwidth_sensitive": 1, "best_effort": 2},
    {"delay_sensitive": True, "bandwidth_sensitive": 1, "best_effort": 2},
    {"delay_sensitive": 0, "bandwidth_sensitive": 1},                       # thiếu
    {"delay_sensitive": 0, "bandwidth_sensitive": 1, "best_effort": 2, "x": 0},
    [0, 1, 2],
])
def test_bad_priority_keeps_weights(cfg, qp) -> None:
    w, got, errs = parse_decision(_txt(weights=GOOD_W, queue_priority=qp), cfg)
    assert w is not None and got is None and errs


def test_integer_valued_float_priority_ok(cfg) -> None:
    _, qp, errs = parse_decision(_txt(weights=GOOD_W, queue_priority={s: 1.0 for s in SERVICE_TYPES}), cfg)
    assert qp == {s: 1 for s in SERVICE_TYPES} and errs == []


def test_n_classes_default_and_config() -> None:
    assert n_priority_classes({}) == 3
    assert n_priority_classes({"queue": {"priority": {"n_classes": 2}}}) == 2


def test_extract_json_prefers_key() -> None:
    assert extract_json('{"a": 1} rồi {"weights": 2}', prefer_key="weights") == {"weights": 2}
    assert extract_json('{"a": 1}', prefer_key="weights") == {"a": 1}
    assert extract_json("[1, 2]") is None
