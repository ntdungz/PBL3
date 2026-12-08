"""Prompt cho bước quyết định trọng số.

- `build_system_prompt(cfg, ...)`: cố định với một (config, bộ cờ) ⇒ prompt caching phía API có
  hiệu lực. Mô tả fitness của GA đúng như `ga/scheduler.py` (D, C, E, phạt), ràng buộc trọng số,
  3 loại dịch vụ; thêm phần ưu tiên hàng đợi khi `control_priority`.
- `build_user_prompt(...)`: trạng thái (summarize_state), tóm tắt nhu cầu, [yêu cầu tiêu biểu khi
  use_intent], [kinh nghiệm RAG], [1–3 chu kỳ gần nhất khi use_reflection]. Có giới hạn token ước
  lượng (`llm.max_prompt_tokens`): vượt thì cắt bớt yêu cầu mẫu → kinh nghiệm → lịch sử.
Prompt viết bằng tiếng Anh (ít token hơn tiếng Việt ~2–3 lần, model hiểu chính xác hơn).
"""
from __future__ import annotations

import json
import math

from core.types import SERVICE_TYPES, WEIGHT_KEYS, EpochRecord, ServiceRequest, Weights
from llm.guardrails import n_priority_classes
from weights.base import default_weights

__all__ = ["build_system_prompt", "build_user_prompt", "decision_schema", "estimate_tokens",
           "prompt_limits", "summarize_requests"]

CHARS_PER_TOKEN = 3.5   # ước lượng thận trọng cho tiếng Anh + JSON (đếm thật: messages.count_tokens)


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def prompt_limits(cfg: dict) -> dict:
    p = (cfg.get("llm") or {}).get("prompt") or {}
    return {"max_prompt_tokens": int((cfg.get("llm") or {}).get("max_prompt_tokens", 2500)),
            "max_sample_requests": int(p.get("max_sample_requests", 5)),
            "max_text_chars": int(p.get("max_text_chars", 200)),
            "max_desc_chars": int(p.get("max_desc_chars", 300)),
            "history_epochs": int((cfg.get("reflection") or {}).get("history_epochs", 3))}


def _r(x: float, nd: int = 3) -> float:
    return round(float(x), nd)


def _j(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _wtuple(w: Weights | None) -> dict:
    if not w:
        return {}
    return {s: [_r(w[s][k], 2) for k in WEIGHT_KEYS] for s in SERVICE_TYPES if s in w}


# =============================================================== schema
def decision_schema(control_priority: bool) -> dict:
    """JSON schema cho structured output (output_config.format)."""
    num3 = {"type": "object", "additionalProperties": False, "required": list(WEIGHT_KEYS),
            "properties": {k: {"type": "number"} for k in WEIGHT_KEYS}}
    props: dict = {
        "rationale": {"type": "string"},
        "weights": {"type": "object", "additionalProperties": False,
                    "required": list(SERVICE_TYPES),
                    "properties": {s: num3 for s in SERVICE_TYPES}},
    }
    req = ["rationale", "weights"]
    if control_priority:
        props["queue_priority"] = {"type": "object", "additionalProperties": False,
                                   "required": list(SERVICE_TYPES),
                                   "properties": {s: {"type": "integer"} for s in SERVICE_TYPES}}
        req.append("queue_priority")
    return {"type": "object", "additionalProperties": False, "required": req, "properties": props}


# =============================================================== system
def build_system_prompt(cfg: dict, *, control_priority: bool = False, use_rag: bool = False,
                        use_intent: bool = False, use_reflection: bool = False) -> str:
    c, g, tr = cfg["constellation"], cfg["ga"], cfg["traffic"]["services"]
    pen, w = g["penalty"], cfg["weights"]
    n_sats = int(c["num_planes"]) * int(c["sats_per_plane"])
    thr = float(cfg["queue"]["congestion_threshold"])
    safe = float(cfg["energy"]["safe_soc"])
    if g.get("congestion_mode", "max_util") == "excess":
        th = g.get("congestion_excess_threshold")
        th = thr if th is None else float(th)
        c_txt = (f"sum over the path's links of the congestion above {th:g} "
                 f"(each fully loaded link adds about 1; 0 when every link is below {th:g})")
    else:
        c_txt = ("the highest link congestion on the path, max(utilisation, predicted queue "
                 "fill); 0 = idle, >= 1 = overloaded")
    ds, bw, be = tr["delay_sensitive"], tr["bandwidth_sensitive"], tr["best_effort"]
    dflt = _wtuple(default_weights(cfg))
    parts = [
        f"""You are the strategy layer of a two-level QoS routing controller for a LEO satellite network: {n_sats} satellites ({c['num_planes']} planes x {c['sats_per_plane']}, {c['altitude_km']} km), links of {cfg['links']['isl_rate_mbps']} Mbps, link queues of {cfg['queue']['capacity_packets']} packets. Every {cfg['sim']['decision_epoch_s']} s you set, for each of three service classes, the weights a genetic algorithm (GA) uses to pick one path per flow among K={cfg['candidates']['k']} candidate paths. You never pick paths yourself.

## How the GA scores flow i of service s (lower is better)
J_i = w[s].delay*D_i + w[s].congestion*C_i + w[s].energy*E_i + penalties_i
- D_i: predicted end-to-end delay (propagation + transmission + M/M/1 queueing under the load of all flows) divided by the flow's best unloaded candidate delay; 1.0 = shortest idle path.
- C_i: {c_txt}.
- E_i: satellite hops weighted by battery (capacity/charge), divided by the fewest satellites among the flow's candidates; >= 1, low-battery satellites count more.
- Penalties per flow: {pen['qos_violation']:g} x (1 + relative excess) if predicted delay exceeds the flow's max delay; {pen['queue_overflow']:g} per overflowing link on the path; {pen['low_battery']:g} per satellite whose battery would fall below {safe:g} of capacity.
D, C, E are all of order 1, so weights compare directly. Penalties dominate, so weights mainly arbitrate among feasible paths; expect second-order effects and avoid extreme swings without evidence.

## Constraints
For each service: delay + congestion + energy = 1, each weight in [{w['w_min']:g}, {w['w_max']:g}]. Values are clipped and renormalised if needed.

## Service classes
- delay_sensitive: {ds['rate_mbps']} Mbps flows, max delay {ds.get('max_delay_ms')} ms. Goal: low delay, meet the deadline.
- bandwidth_sensitive: {bw['rate_mbps']} Mbps flows, target loss <= {bw.get('max_loss')}. Goal: avoid congested or unbalanced queues.
- best_effort: {be['rate_mbps']} Mbps flows, no constraint. Goal: few hops, low resource and energy use.
Default weights [delay, congestion, energy] (used if your answer is invalid): {_j(dflt)}

## Network state fields
queue_mean / queue_p90: mean / 90th percentile of packets queued per satellite. n_hot_sats: satellites with more than {cfg['queue']['hot_queue_packets']} queued packets. n_congested_links: directed links with queue >= {thr:g} of capacity. n_low_battery_sats: satellites below {safe:g} state of charge. n_failed_nodes: failed satellites/stations. load_ratio: mean load/capacity of the busiest 10% of links (> 1 = hot links overloaded). service_mix: share of active flows per service. recent_loss_rate, recent_delay_ms: measured over the last epoch."""
    ]
    if control_priority:
        n = n_priority_classes(cfg)
        rng = (f"0 = highest ... {n - 1} = lowest" if n > 1 else
               "only class 0 is configured, so return 0 for every service")
        parts.append(f"""## Queue priority classes
You also set a strict-priority queue class per service for the next epoch: {rng}. At every link, queued packets of a higher class are always sent before lower classes; equal classes share one FIFO. Flows that carry their own class (for example urgent requests = 0) keep it regardless of your choice. Priority protects the favoured service at bottleneck links, where re-routing cannot help; but strict priority can starve lower classes under overload, and a wrong order hurts the services that need protection. Giving every service the same class means plain FIFO.""")
    if use_intent:
        parts.append("## Operator requests\nThe user message lists some active requests, partly in the operator's own words. Honour explicit needs (deadlines, urgency) when choosing weights.")
    if use_rag:
        parts.append("## Retrieved experiences\nThe user message may include past network states similar to the current one, with the weights that worked best there in offline tests. Treat them as evidence, not orders; adapt to differences in state.")
    if use_reflection:
        parts.append("## Recent epochs\nThe user message shows the weights used in recent epochs and the results per service. Adjust incrementally: change what failed a service's goal, keep what worked.")
    out = ('{"rationale": "<one or two sentences>", "weights": {"delay_sensitive": '
           '{"delay": x, "congestion": x, "energy": x}, "bandwidth_sensitive": {...}, '
           '"best_effort": {...}}')
    out += ', "queue_priority": {"delay_sensitive": c, "bandwidth_sensitive": c, "best_effort": c}}' if control_priority else "}"
    parts.append(f"## Output\nDecide briefly, then reply with one JSON object only:\n{out}")
    return "\n\n".join(parts)


# =============================================================== user
def summarize_requests(requests: list[ServiceRequest]) -> dict:
    """Số luồng, tổng tốc độ, số luồng khẩn cấp (priority = 0), hạn trễ nhỏ nhất theo dịch vụ."""
    out = {}
    for s in SERVICE_TYPES:
        rs = [r for r in requests if r.service == s]
        d = [r.max_delay_ms for r in rs if r.max_delay_ms is not None]
        out[s] = {"flows": len(rs), "total_mbps": _r(sum(r.rate_mbps for r in rs), 1),
                  "urgent": sum(1 for r in rs if r.priority == 0)}
        if d:
            out[s]["min_max_delay_ms"] = _r(min(d), 1)
    return out


def _sample_requests(requests: list[ServiceRequest], n: int, max_chars: int) -> list[str]:
    if n <= 0:
        return []
    groups: dict[tuple, list[int]] = {}       # gộp yêu cầu giống hệt nhau
    for i, r in enumerate(requests):
        groups.setdefault((r.service, r.src, r.dst, r.rate_mbps, r.max_delay_ms, r.raw_text,
                           r.priority), []).append(i)
    order = sorted(groups.values(), key=lambda ix: (requests[ix[0]].priority != 0,
                                                    requests[ix[0]].raw_text is None, -len(ix),
                                                    ix[0]))
    lines = []
    for ix in order[:n]:
        r = requests[ix[0]]
        tag = "[urgent] " if r.priority == 0 else ""
        dl = f" <= {r.max_delay_ms:g} ms" if r.max_delay_ms is not None else ""
        cnt = f" (x{len(ix)})" if len(ix) > 1 else ""
        line = f"- {tag}{r.service} {r.src} -> {r.dst}, {r.rate_mbps:g} Mbps{dl}{cnt}"
        if r.raw_text:
            t = " ".join(r.raw_text.split())
            t = t if len(t) <= max_chars else t[: max_chars - 3] + "..."
            line += f': "{t}"'
        lines.append(line)
    return lines


def _retrieved_lines(items: list[dict], n: int, max_chars: int) -> list[str]:
    lines = []
    for it in items[:n]:
        desc = str(it.get("description", "")).strip()
        desc = desc if len(desc) <= max_chars else desc[: max_chars - 3] + "..."
        rec = {"id": it.get("id"), "state": it.get("state"),
               "best_weights": _wtuple(it.get("best_weights")), "metrics": it.get("metrics")}
        lines.append(f"- {desc} {_j({k: v for k, v in rec.items() if v not in (None, {}, '')})}")
    return lines


def _history_lines(history: list[EpochRecord], n: int) -> list[str]:
    lines = []
    for rec in history[-n:] if n > 0 else []:
        info = rec.get("info") or {}
        st = rec.get("state") or {}
        head = {"t_end_s": _r(rec.get("t", 0), 0),
                "weights": _wtuple(rec.get("weights")),
                "load_ratio": st.get("load_ratio"), "loss_at_start": st.get("recent_loss_rate")}
        if info.get("queue_priority"):
            head["queue_priority"] = info["queue_priority"]
        if info.get("fallback"):
            head["fallback"] = True
        res = {}
        for s, m in (rec.get("metrics") or {}).items():
            if not m or not m.get("n_flows"):
                continue
            res[s] = {"n": m["n_flows"], "delay_ms": _r(m["delay_ms"], 1),
                      "loss": _r(m["loss_rate"], 4), "qos_viol": _r(m["qos_violation_rate"], 3),
                      "mbps": _r(m["throughput_mbps"], 1)}
        lines.append(f"- {_j(head)} -> {_j(res)}")
    return lines


def _render(state: dict, req_sum: dict, n_req: int, samples: list[str], retrieved: list[str],
            hist: list[str], control_priority: bool) -> str:
    parts = [f"## Network state\n{_j(state)}",
             f"## Active demand ({n_req} flows)\n{_j(req_sum)}"]
    if samples:
        parts.append("## Sample requests\n" + "\n".join(samples))
    if retrieved:
        parts.append("## Retrieved experiences\n" + "\n".join(retrieved))
    if hist:
        parts.append("## Recent epochs (weights [delay, congestion, energy] -> results)\n"
                     + "\n".join(hist))
    task = "Return the weights" + (" and queue priority classes" if control_priority else "")
    parts.append(f"## Task\n{task} for the next epoch as one JSON object.")
    return "\n\n".join(parts)


def build_user_prompt(state: dict, requests: list[ServiceRequest], history: list[EpochRecord],
                      cfg: dict, *, use_intent: bool = False, retrieved: list[dict] | None = None,
                      use_reflection: bool = False, control_priority: bool = False) -> str:
    lim = prompt_limits(cfg)
    req_sum = summarize_requests(requests)
    n_s = lim["max_sample_requests"] if use_intent else 0
    n_r = len(retrieved or [])
    n_h = lim["history_epochs"] if use_reflection else 0
    while True:
        text = _render(state, req_sum, len(requests),
                       _sample_requests(requests, n_s, lim["max_text_chars"]),
                       _retrieved_lines(retrieved or [], n_r, lim["max_desc_chars"]),
                       _history_lines(history, n_h), control_priority)
        if estimate_tokens(text) <= lim["max_prompt_tokens"]:
            return text
        # cắt dần: yêu cầu mẫu → kinh nghiệm → lịch sử (giữ tối thiểu 1 mục mỗi loại nếu có)
        if n_s > 1:
            n_s -= 1
        elif n_r > 1:
            n_r -= 1
        elif n_h > 1:
            n_h -= 1
        elif n_s == 1:
            n_s = 0
        else:
            return text[: int(lim["max_prompt_tokens"] * CHARS_PER_TOKEN)]
