"""llm/intent.py: resolver, parse (tốt/hỏng), nhãn khẩn cấp, annotate_flows, đánh giá."""
from __future__ import annotations

import json

import pytest

from core.types import Flow, ServiceRequest
from llm.client import FakeClient, LLMError
from llm.intent import (CityResolver, IntentParser, annotate_flows, build_intent_system_prompt,
                        evaluate_intents, intent_schema, load_intents, parse_request)
from sim.config import load_config

CITIES = ["Tokyo", "Delhi", "São-Paulo", "Mumbai-(Bombay)", "New-York-Newark", "Dhaka",
          "Al-Qahirah-(Cairo)", "Shanghai", "Karachi", "Beijing", "Guangzhou--Guangdong"]
CFG = load_config(overrides={"queue": {"priority": {"n_classes": 3}}})


def _ans(**kw) -> str:
    d = {"src": "Tokyo", "dst": "Delhi", "service": "delay_sensitive", "rate_mbps": 2,
         "max_delay_ms": 80, "priority": None}
    d.update(kw)
    return json.dumps(d, ensure_ascii=False)


def test_city_resolver() -> None:
    r = CityResolver(CITIES)
    assert r.resolve("Tokyo") == "Tokyo"
    assert r.resolve("tokyo") == "Tokyo"
    assert r.resolve("Sao Paulo") == "São-Paulo"
    assert r.resolve("Bombay") == "Mumbai-(Bombay)" and r.resolve("Mumbai") == "Mumbai-(Bombay)"
    assert r.resolve("Cairo") == "Al-Qahirah-(Cairo)"
    assert r.resolve("New York") == "New-York-Newark"
    assert r.resolve("Guangzhou") == "Guangzhou--Guangdong"
    assert r.resolve("Hà Nội") is None and r.resolve("") is None and r.resolve(None) is None


def test_parse_good() -> None:
    c = FakeClient(_ans())
    req, errs = parse_request("video call Tokyo-Delhi < 80 ms", CFG, c, cities=CITIES)
    assert errs == [] and req == ServiceRequest("Tokyo", "Delhi", "delay_sensitive", 2.0, 80.0,
                                                raw_text="video call Tokyo-Delhi < 80 ms")
    system, user, schema = c.calls[0]
    assert "Station list: Tokyo" in system and "Examples" not in system
    assert user.startswith("Request: ") and schema["properties"]["src"]["enum"] == CITIES


def test_parse_with_extra_text_and_alias() -> None:
    c = FakeClient("Here you go:\n" + _ans(src="Bombay", dst="New York", service="best_effort",
                                           rate_mbps=None, max_delay_ms=None))
    req, errs = parse_request("sync logs", CFG, c, cities=CITIES)
    assert errs == [] and (req.src, req.dst, req.rate_mbps) == ("Mumbai-(Bombay)",
                                                                "New-York-Newark", 5.0)


def test_emergency_label() -> None:
    c = FakeClient(_ans(src="Dhaka", dst="Cairo", priority=0))
    req, _ = parse_request("KHẨN CẤP: cứu hộ lũ ở Dhaka cần thoại tới Cairo", CFG, c, cities=CITIES)
    assert req.priority == 0 and req.dst == "Al-Qahirah-(Cairo)"


@pytest.mark.parametrize("answer", [
    "không phải json",
    '{"src": "Tokyo", "dst": ',                              # cắt cụt
    _ans(src="Hà Nội"),                                      # thành phố lạ
    _ans(dst="Tokyo"),                                       # src == dst
    _ans(service="video"),
    _ans(rate_mbps=-2),
    _ans(rate_mbps="nhanh"),
    _ans(max_delay_ms=0),
    _ans(priority=5),                                        # ngoài [0, 2]
    _ans(priority=0.5),
])
def test_parse_bad(answer) -> None:
    req, errs = parse_request("x", CFG, FakeClient(answer), cities=CITIES)
    assert req is None and errs


def test_llm_error_not_memoized() -> None:
    c = FakeClient([LLMError("mạng"), _ans()])
    p = IntentParser(CFG, c, CITIES)
    assert p.parse("a")[0] is None
    assert p.parse("a")[0] is not None                      # thử lại được


def test_few_shot_prompt_filters_unknown_cities() -> None:
    s = build_intent_system_prompt(CFG, CITIES, few_shot=True)
    assert "Examples:" in s and "Karachi" in s
    s2 = build_intent_system_prompt(CFG, ["Tokyo", "Delhi"], few_shot=True)
    assert s2.count("Request:") == 1                        # chỉ còn ví dụ Tokyo→Delhi


def test_intent_schema() -> None:
    s = intent_schema(CITIES, 3)
    assert s["additionalProperties"] is False and len(s["required"]) == 6
    assert {"type": "null"} in s["properties"]["priority"]["anyOf"]


def test_parse_many_dedups() -> None:
    c = FakeClient(lambda s, u: _ans(src="Dhaka" if "a" in u else "Tokyo"))
    p = IntentParser(CFG, c, CITIES)
    out = p.parse_many(["a", "b", "a", "a"])
    assert len(c.calls) == 2 and [r.src for r, _ in out] == ["Dhaka", "Tokyo", "Dhaka", "Dhaka"]


def test_parser_loads_cities_from_topology() -> None:
    p = IntentParser(CFG, FakeClient(_ans()))
    assert "Tokyo" in p.cities and len(p.cities) == 100


def _flows() -> list[Flow]:
    return [Flow(i, ServiceRequest("Shanghai", "Beijing", "best_effort", 5.0), float(i), 150.0)
            for i in range(3)]


def test_annotate_flows() -> None:
    fl = _flows()
    p = IntentParser(CFG, FakeClient(_ans(src="Dhaka", dst="Cairo", priority=0)), CITIES)
    out = annotate_flows(fl, ["khẩn cấp", None, "khẩn cấp"], p)
    assert out[0].request.priority == 0 and out[0].request.src == "Dhaka"
    assert out[1].request == fl[1].request and out[1].request is not fl[1].request
    assert fl[0].request.priority is None                   # bản gốc không bị đổi
    assert (out[0].start_t, out[0].size_mb, out[0].id) == (0.0, 150.0, 0)
    only = annotate_flows(fl, {2: "khẩn cấp"}, p, fields=("priority",))
    assert only[2].request.priority == 0 and only[2].request.src == "Shanghai"
    assert only[2].request.raw_text == "khẩn cấp" and only[0].request.priority is None
    bad = annotate_flows(fl, {0: "?"}, IntentParser(CFG, FakeClient("rác"), CITIES))
    assert bad[0].request.src == "Shanghai" and bad[0].request.raw_text == "?"
    with pytest.raises(ValueError):
        annotate_flows(fl, ["a"], p)


def test_evaluate_intents() -> None:
    g = lambda svc, pr=None: ServiceRequest("Tokyo", "Delhi", svc, 2.0, priority=pr)  # noqa: E731
    pairs = [
        (g("delay_sensitive", 0), g("delay_sensitive", 0)),           # đúng, TP
        (g("best_effort"), g("bandwidth_sensitive")),                 # sai dịch vụ
        (None, g("best_effort", 0)),                                  # parse lỗi, FN
        (g("best_effort", 0), g("best_effort")),                      # đúng, FP
    ]
    r = evaluate_intents(pairs)
    assert r["n"] == 4 and r["accuracy"] == 0.5 and r["parse_failures"] == 1
    assert r["per_service"]["bandwidth_sensitive"] == {"n": 1, "accuracy": 0.0}
    assert r["per_service"]["best_effort"] == {"n": 2, "accuracy": 0.5}
    assert r["field_accuracy"]["src"] == 0.75 and r["field_accuracy"]["service"] == 0.5
    u = r["urgent"]
    assert (u["tp"], u["fp"], u["fn"], u["tn"]) == (1, 1, 1, 1)
    assert u["precision"] == 0.5 and u["recall"] == 0.5 and u["f1"] == 0.5
    assert evaluate_intents([])["accuracy"] is None


def test_load_intents(tmp_path) -> None:
    p = tmp_path / "test.jsonl"
    rows = [{"id": "t1", "text": "a", "verified": True, "source": "human",
             "label": {"src": "Tokyo", "dst": "Delhi", "service": "delay_sensitive",
                       "rate_mbps": 2, "max_delay_ms": 100, "priority": 0}},
            {"id": "t2", "text": "b", "verified": False, "source": "llm_draft",
             "label": {"src": "Dhaka", "dst": "Karachi", "service": "best_effort",
                       "rate_mbps": 5, "max_delay_ms": None, "priority": None}}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    all_ = load_intents(p)
    assert len(all_) == 2 and all_[0][1].priority == 0 and all_[0][1].raw_text == "a"
    assert len(load_intents(p, verified_only=True)) == 1
