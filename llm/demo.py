"""In prompt sẽ gửi cho LLM với một state mẫu (KHÔNG gọi API).

    .venv/bin/python -m llm.demo                       # GA-LLM (không cờ)
    .venv/bin/python -m llm.demo --rag --intent --reflection --priority
    .venv/bin/python -m llm.demo --intent-parser [--few-shot]   # prompt phân tích câu yêu cầu
"""
from __future__ import annotations

import argparse

from core.types import EpochRecord, ServiceRequest
from llm.prompts import build_system_prompt, build_user_prompt, decision_schema, estimate_tokens
from sim.config import load_config

SAMPLE_STATE = {"queue_mean": 6.2, "queue_p90": 18.0, "n_hot_sats": 9, "n_congested_links": 14,
                "n_low_battery_sats": 0, "n_failed_nodes": 1, "load_ratio": 1.18,
                "service_mix": {"delay_sensitive": 0.31, "bandwidth_sensitive": 0.27,
                                "best_effort": 0.42},
                "recent_loss_rate": 0.041, "recent_delay_ms": 92.5}

SAMPLE_REQUESTS = (
    [ServiceRequest("Tokyo", "Delhi", "delay_sensitive", 2, 100) for _ in range(30)]
    + [ServiceRequest("Shanghai", "São-Paulo", "bandwidth_sensitive", 20) for _ in range(26)]
    + [ServiceRequest("Mumbai-(Bombay)", "New-York-Newark", "best_effort", 5) for _ in range(40)]
    + [ServiceRequest("Dhaka", "Al-Qahirah-(Cairo)", "delay_sensitive", 2, 100,
                      raw_text="KHẨN CẤP: đội cứu hộ lũ lụt ở Dhaka cần kênh thoại tới Cairo ngay.",
                      priority=0)]
)


def _metrics(delay: float, loss: float, viol: float, n: int, mbps: float) -> dict:
    return {"n_flows": n, "delay_ms": delay, "per_hop_delay_ms": delay / 6, "loss_rate": loss,
            "throughput_mbps": mbps, "qos_violation_rate": viol}


SAMPLE_HISTORY: list[EpochRecord] = [
    EpochRecord(t=60.0 * (i + 1), state={**SAMPLE_STATE, "load_ratio": 1.0 + 0.08 * i},
                weights={"delay_sensitive": {"delay": 0.7, "congestion": 0.2, "energy": 0.1},
                         "bandwidth_sensitive": {"delay": 0.2, "congestion": 0.6, "energy": 0.2},
                         "best_effort": {"delay": 0.2, "congestion": 0.3, "energy": 0.5}},
                metrics={"delay_sensitive": _metrics(88 + 4 * i, 0.03, 0.12 + 0.03 * i, 30, 58),
                         "bandwidth_sensitive": _metrics(95, 0.05 + 0.01 * i, 0.3, 26, 470),
                         "best_effort": _metrics(90, 0.04, 0.0, 40, 190)},
                info={"fallback": False})
    for i in range(3)
]

SAMPLE_RETRIEVED = [
    {"id": "kb-0017", "description": "Load 2, one failed satellite, hot links over the Pacific; "
     "raising congestion weight for bandwidth flows cut loss by 1.1 points.",
     "state": {"load_ratio": 1.12, "n_congested_links": 12, "n_failed_nodes": 1},
     "best_weights": {"delay_sensitive": {"delay": 0.6, "congestion": 0.3, "energy": 0.1},
                      "bandwidth_sensitive": {"delay": 0.1, "congestion": 0.8, "energy": 0.1},
                      "best_effort": {"delay": 0.2, "congestion": 0.4, "energy": 0.4}},
     "metrics": {"loss_rate": 0.031, "qos_violation_rate": 0.11}},
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--rag", action="store_true")
    ap.add_argument("--intent", action="store_true")
    ap.add_argument("--reflection", action="store_true")
    ap.add_argument("--priority", action="store_true", help="bật llm.control_priority")
    ap.add_argument("--intent-parser", action="store_true", help="in prompt của intent parser")
    ap.add_argument("--few-shot", action="store_true")
    ap.add_argument("--schema", action="store_true", help="in cả JSON schema")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)

    if a.intent_parser:
        from llm.intent import build_intent_system_prompt
        from topology import load_topology
        system = build_intent_system_prompt(cfg, load_topology(cfg).gs_names, a.few_shot)
        user = "Request: " + SAMPLE_REQUESTS[-1].raw_text
    else:
        system = build_system_prompt(cfg, control_priority=a.priority, use_rag=a.rag,
                                     use_intent=a.intent, use_reflection=a.reflection)
        user = build_user_prompt(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY, cfg,
                                 use_intent=a.intent, retrieved=SAMPLE_RETRIEVED if a.rag else None,
                                 use_reflection=a.reflection, control_priority=a.priority)
    bar = "=" * 78
    print(f"{bar}\nSYSTEM (~{estimate_tokens(system)} token ước lượng)\n{bar}\n{system}\n")
    print(f"{bar}\nUSER (~{estimate_tokens(user)} token ước lượng)\n{bar}\n{user}\n")
    if a.schema and not a.intent_parser:
        import json
        print(f"{bar}\nSCHEMA\n{bar}\n{json.dumps(decision_schema(a.priority), indent=1)}")
    lc = cfg["llm"]
    print(f"{bar}\nmodel={lc['model']} effort={lc.get('effort')} max_tokens={lc['max_tokens']} "
          f"(không gọi API)")


if __name__ == "__main__":
    main()
