"""llm/prompts.py: đủ phần theo cờ, đúng tham số config, giới hạn độ dài."""
from __future__ import annotations

from core.types import SERVICE_TYPES, ServiceRequest
from llm.demo import SAMPLE_HISTORY, SAMPLE_REQUESTS, SAMPLE_RETRIEVED, SAMPLE_STATE
from llm.prompts import (build_system_prompt, build_user_prompt, decision_schema, estimate_tokens,
                         summarize_requests)
from sim.config import load_config

CFG = load_config(overrides={"queue": {"priority": {"n_classes": 3}}})


def test_system_prompt_reflects_config_and_is_deterministic() -> None:
    cfg = load_config(overrides={"ga": {"penalty": {"qos_violation": 37.0}},
                                 "weights": {"w_min": 0.07}})
    s = build_system_prompt(cfg)
    assert s == build_system_prompt(cfg)
    assert "37 x" in s and "0.07" in s and "max delay 100 ms" in s
    for svc in SERVICE_TYPES:
        assert svc in s
    for k in ("queue_mean", "n_hot_sats", "load_ratio", "recent_loss_rate"):
        assert k in s
    assert "Queue priority" not in s and "queue_priority" not in s


def test_system_prompt_sections_by_flag() -> None:
    s = build_system_prompt(CFG, control_priority=True, use_rag=True, use_intent=True,
                            use_reflection=True)
    for h in ("## Queue priority classes", "## Operator requests", "## Retrieved experiences",
              "## Recent epochs", '"queue_priority"', "0 = highest ... 2 = lowest"):
        assert h in s
    one = build_system_prompt(load_config(overrides={"queue": {"priority": {"n_classes": 1}}}),
                              control_priority=True)
    assert "only class 0" in one


def test_system_prompt_congestion_mode_excess() -> None:
    s = build_system_prompt(load_config(overrides={"ga": {"congestion_mode": "excess"}}))
    assert "congestion above 0.7" in s


def test_user_prompt_sections_by_flag() -> None:
    base = build_user_prompt(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY, CFG)
    assert "## Network state" in base and "## Active demand (97 flows)" in base
    for h in ("Sample requests", "Retrieved experiences", "Recent epochs", "KHẨN CẤP"):
        assert h not in base
    full = build_user_prompt(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY, CFG, use_intent=True,
                             retrieved=SAMPLE_RETRIEVED, use_reflection=True,
                             control_priority=True)
    for h in ("## Sample requests", "[urgent]", "KHẨN CẤP", "## Retrieved experiences", "kb-0017",
              "## Recent epochs", "t_end_s", "queue priority classes"):
        assert h in full
    # reflection lấy tối đa reflection.history_epochs bản ghi gần nhất
    cfg1 = load_config(overrides={"reflection": {"history_epochs": 1}})
    one = build_user_prompt(SAMPLE_STATE, [], SAMPLE_HISTORY, cfg1, use_reflection=True)
    assert one.count("t_end_s") == 1 and '"t_end_s":180' in one


def test_summarize_requests() -> None:
    s = summarize_requests(SAMPLE_REQUESTS)
    assert s["delay_sensitive"] == {"flows": 31, "total_mbps": 62.0, "urgent": 1,
                                    "min_max_delay_ms": 100.0}
    assert s["bandwidth_sensitive"]["total_mbps"] == 520.0


def test_length_limit_with_huge_inputs() -> None:
    reqs = [ServiceRequest(f"City{i}", f"Town{i}", SERVICE_TYPES[i % 3], 2.0, 100.0,
                           raw_text="x" * 5000, priority=0 if i % 7 == 0 else None)
            for i in range(2000)]
    retrieved = [{**SAMPLE_RETRIEVED[0], "id": f"kb{i}", "description": "y" * 5000} for i in range(50)]
    history = SAMPLE_HISTORY * 30
    cfg = load_config(overrides={"reflection": {"history_epochs": 50},
                                 "llm": {"prompt": {"max_sample_requests": 100}}})
    text = build_user_prompt(SAMPLE_STATE, reqs, history, cfg, use_intent=True,
                             retrieved=retrieved, use_reflection=True)
    assert estimate_tokens(text) <= cfg["llm"]["max_prompt_tokens"]
    assert "## Network state" in text and "## Task" in text
    assert "x" * 300 not in text                      # câu gốc bị cắt


def test_small_limit_trims_optional_sections_first() -> None:
    cfg = load_config(overrides={"llm": {"max_prompt_tokens": 500}})
    text = build_user_prompt(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY, cfg, use_intent=True,
                             retrieved=SAMPLE_RETRIEVED * 3, use_reflection=True)
    assert estimate_tokens(text) <= 500
    assert "## Network state" in text and "## Active demand" in text


def test_default_prompt_size_is_modest() -> None:
    s = build_system_prompt(CFG, control_priority=True, use_rag=True, use_intent=True,
                            use_reflection=True)
    u = build_user_prompt(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY, CFG, use_intent=True,
                          retrieved=SAMPLE_RETRIEVED, use_reflection=True)
    assert estimate_tokens(s) < 1500 and estimate_tokens(u) < 1500


def test_decision_schema() -> None:
    s = decision_schema(False)
    assert s["required"] == ["rationale", "weights"] and s["additionalProperties"] is False
    assert set(s["properties"]["weights"]["properties"]) == set(SERVICE_TYPES)
    s2 = decision_schema(True)
    assert "queue_priority" in s2["required"]
    assert s2["properties"]["queue_priority"]["properties"]["best_effort"] == {"type": "integer"}
