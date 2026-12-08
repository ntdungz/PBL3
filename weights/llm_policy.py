"""LLMWeights: bộ sinh trọng số bằng LLM (± RAG, ± intent, ± reflection).

decide(): dựng prompt (llm/prompts.py) → client.complete (cache, log) → guardrails → (weights, info).
Mọi lỗi (mạng, timeout, refusal, JSON hỏng) đều không làm sập mô phỏng: trả FixedWeights và
info["fallback"] = True.

info: latency_ms (độ trễ LLM; cache hit ⇒ latency gốc), fallback, reasoning (rút gọn),
retrieved_ids, cached, input_tokens, output_tokens, errors, called (có gọi LLM ở chu kỳ này không),
model; thêm queue_priority khi llm.control_priority bật và phần đó hợp lệ.

llm.call_mode: every_epoch (mặc định) | on_anomaly — chỉ gọi khi có bất thường (nghẽn, nút hỏng,
mất gói vượt ngưỡng trong llm.anomaly, như CORE-LEO); chu kỳ khác giữ quyết định trước.
"""
from __future__ import annotations

import time
from typing import Protocol, runtime_checkable

from core.types import EpochRecord, ServiceRequest, Weights
from llm.client import LLMClient, LLMError, make_client
from llm.guardrails import parse_decision_full
from llm.prompts import build_system_prompt, build_user_prompt, decision_schema
from weights.fixed import FixedWeights

__all__ = ["LLMWeights", "Retriever", "is_anomalous"]

REASONING_CHARS = 300


@runtime_checkable
class Retriever(Protocol):
    """Giao diện tối thiểu của bộ truy xuất RAG (rag/ cài sau). Mỗi phần tử trả về nên có
    id, description, state, best_weights, metrics."""

    def retrieve(self, state: dict, k: int) -> list[dict]:
        ...


def is_anomalous(state: dict, cfg: dict) -> bool:
    """Bất thường nếu bất kỳ ngưỡng nào trong llm.anomaly bị chạm (null = bỏ qua ngưỡng đó)."""
    a = (cfg.get("llm") or {}).get("anomaly") or {}
    checks = (("n_congested_links", "min_congested_links"), ("n_failed_nodes", "min_failed_nodes"),
              ("recent_loss_rate", "min_loss_rate"), ("load_ratio", "min_load_ratio"))
    for key, thr_key in checks:
        thr = a.get(thr_key)
        if thr is not None and float(state.get(key, 0) or 0) >= float(thr):
            return True
    return False


class LLMWeights:
    def __init__(self, cfg: dict, client: LLMClient | None = None, *, use_rag: bool = False,
                 use_intent: bool = False, use_reflection: bool = False,
                 retriever: Retriever | None = None) -> None:
        if use_rag and retriever is None:
            raise ValueError("LLMWeights(use_rag=True) cần một retriever có retrieve(state, k) "
                             "(rag/ chưa cài)")
        self.cfg = cfg
        self.client = client if client is not None else make_client(cfg)
        self.use_rag, self.use_intent, self.use_reflection = use_rag, use_intent, use_reflection
        self.retriever = retriever
        lc = cfg.get("llm") or {}
        self.control_priority = bool(lc.get("control_priority", False))
        self.structured = bool(lc.get("structured_output", True))
        self.call_mode = str(lc.get("call_mode", "every_epoch"))
        if self.call_mode not in ("every_epoch", "on_anomaly"):
            raise ValueError(f"llm.call_mode phải là every_epoch|on_anomaly, nhận {self.call_mode!r}")
        self.top_k = int((cfg.get("rag") or {}).get("top_k", 3))
        self.system_prompt = build_system_prompt(
            cfg, control_priority=self.control_priority, use_rag=use_rag,
            use_intent=use_intent, use_reflection=use_reflection)
        self.schema = decision_schema(self.control_priority) if self.structured else None
        self._fixed = FixedWeights(cfg)
        self._last: tuple[Weights, dict | None] | None = None

    # ------------------------------------------------------------------
    def build_prompts(self, state: dict, requests: list[ServiceRequest],
                      history: list[EpochRecord]) -> tuple[str, str, list[dict]]:
        retrieved = self.retriever.retrieve(state, self.top_k) if self.use_rag else []
        user = build_user_prompt(state, requests, history, self.cfg, use_intent=self.use_intent,
                                 retrieved=retrieved, use_reflection=self.use_reflection,
                                 control_priority=self.control_priority)
        return self.system_prompt, user, retrieved

    def _fallback(self, t0: float, errors: list[str], base: dict) -> tuple[Weights, dict]:
        w, _ = self._fixed.decide({}, [], [])
        info = {**base, "fallback": True, "errors": errors,
                "reasoning": "fallback FixedWeights: " + "; ".join(errors)[:REASONING_CHARS]}
        info.setdefault("latency_ms", (time.perf_counter() - t0) * 1e3)
        return w, info

    def decide(self, state: dict, requests: list[ServiceRequest],
               history: list[EpochRecord]) -> tuple[Weights, dict]:
        t0 = time.perf_counter()
        base = {"latency_ms": 0.0, "fallback": False, "reasoning": "", "retrieved_ids": [],
                "cached": False, "input_tokens": 0, "output_tokens": 0, "errors": [],
                "called": False, "model": self.client.model}
        if (self.call_mode == "on_anomaly" and self._last is not None
                and not is_anomalous(state, self.cfg)):
            w, qp = self._last
            info = {**base, "latency_ms": (time.perf_counter() - t0) * 1e3,
                    "reasoning": "giữ quyết định chu kỳ trước (không bất thường)"}
            if self.control_priority and qp:
                info["queue_priority"] = dict(qp)
            return {s: dict(v) for s, v in w.items()}, info
        try:
            system, user, retrieved = self.build_prompts(state, requests, history)
        except Exception as e:  # noqa: BLE001 — retriever/prompt lỗi cũng không được làm sập mô phỏng
            del base["latency_ms"]
            return self._fallback(t0, [f"dựng prompt lỗi: {type(e).__name__}: {e}"], base)
        base["retrieved_ids"] = [r.get("id") for r in retrieved]
        base["called"] = True
        try:
            resp = self.client.complete(system, user, schema=self.schema)
        except LLMError as e:
            del base["latency_ms"]
            return self._fallback(t0, [f"{type(e).__name__}: {e}"], base)
        except Exception as e:  # noqa: BLE001
            del base["latency_ms"]
            return self._fallback(t0, [f"lỗi không mong đợi: {type(e).__name__}: {e}"], base)
        base.update(latency_ms=float(resp.latency_ms), cached=resp.cached,
                    input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                    model=resp.model)
        d = parse_decision_full(resp.text, self.cfg)
        base["reasoning"] = d.rationale[:REASONING_CHARS]
        if d.weights is None:
            return self._fallback(t0, d.errors, base)
        info = {**base, "errors": d.errors}
        qp = d.queue_priority if self.control_priority else None
        if qp:
            info["queue_priority"] = qp
        self._last = (d.weights, qp)
        return d.weights, info
