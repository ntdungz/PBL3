"""Một lời gọi THẬT tới claude-opus-5-5 (bỏ qua nếu không có credential).

Credential: ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN hoặc profile `ant auth login`
(~/.config/anthropic). Cache bật (llm_cache/) nên chạy lại không tốn thêm phí.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from llm.demo import SAMPLE_HISTORY, SAMPLE_REQUESTS, SAMPLE_STATE
from sim.config import load_config


def _has_credential() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    d = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "anthropic" / "credentials"
    return d.is_dir() and any(d.glob("*.json"))


@pytest.mark.skipif(not _has_credential(), reason="không có credential Anthropic")
def test_live_decide() -> None:
    from llm.client import AnthropicClient
    from weights.llm_policy import LLMWeights
    cfg = load_config()
    pol = LLMWeights(cfg, AnthropicClient(cfg), use_intent=True, use_reflection=True)
    w, info = pol.decide(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY)
    assert not info["fallback"], info["errors"]
    assert info["input_tokens"] > 0 and info["latency_ms"] > 0
    print(f"\nlatency={info['latency_ms']:.0f} ms in={info['input_tokens']} "
          f"out={info['output_tokens']} cached={info['cached']} model={info['model']}\n{w}\n"
          f"{info['reasoning']}")
