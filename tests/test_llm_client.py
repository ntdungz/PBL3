"""llm/client.py: cache, log, lỗi; AnthropicClient/OllamaClient với SDK/HTTP giả."""
from __future__ import annotations

import json
from types import SimpleNamespace

import anthropic
import pytest

from llm.client import (FALLBACK_BETA, AnthropicClient, FakeClient, LLMError, LLMRefusal,
                        OllamaClient, make_client)
from sim.config import load_config


@pytest.fixture
def lcfg(tmp_path) -> dict:
    return {"llm": {"model": "x", "cache_dir": str(tmp_path / "cache"),
                    "log_dir": str(tmp_path / "logs"), "effort": "medium", "max_tokens": 100}}


def test_cache_miss_then_hit_keeps_original_latency(lcfg) -> None:
    c = FakeClient("hello", lcfg, latency_ms=4321.0, cache=True)
    r1 = c.complete("sys", "user")
    assert (r1.text, r1.cached, r1.latency_ms) == ("hello", False, 4321.0)
    c.fake_latency = 1.0
    r2 = c.complete("sys", "user")
    assert r2.cached and r2.latency_ms == 4321.0 and r2.text == "hello"
    assert c.n_calls == 1 and len(c.calls) == 1
    c.complete("sys", "other user")                        # prompt khác ⇒ miss
    assert c.n_calls == 2
    # client mới, cùng thư mục cache ⇒ vẫn hit (tái lập khi chạy lại)
    c2 = FakeClient("KHÁC", lcfg, cache=True)
    assert c2.complete("sys", "user").text == "hello" and c2.n_calls == 0


def test_cache_key_depends_on_schema_and_effort(lcfg) -> None:
    c = FakeClient("x", lcfg, cache=True)
    k0 = c.cache_key("s", "u")
    assert k0 != c.cache_key("s", "u", {"type": "object"})
    c.effort = "high"
    assert k0 != c.cache_key("s", "u")


def test_cache_disabled(lcfg) -> None:
    c = FakeClient("x", lcfg, cache=False)
    c.complete("s", "u"), c.complete("s", "u")
    assert c.n_calls == 2


def test_log_jsonl(lcfg, tmp_path) -> None:
    c = FakeClient("resp", lcfg, cache=True)
    c.complete("sys", "user"), c.complete("sys", "user")
    lines = [json.loads(x) for x in (tmp_path / "logs" / "llm_calls.jsonl").read_text().splitlines()]
    assert len(lines) == 2
    assert [x["cached"] for x in lines] == [False, True]
    for x in lines:
        for k in ("time", "key", "model", "latency_ms", "input_tokens", "output_tokens",
                  "stop_reason", "len_system", "len_user", "len_response", "system", "response"):
            assert k in x
    lcfg["llm"]["log_text"] = False
    FakeClient("resp", lcfg).complete("a", "b")
    last = json.loads((tmp_path / "logs" / "llm_calls.jsonl").read_text().splitlines()[-1])
    assert "system" not in last and "response" not in last


def test_refusal_and_truncation_raise_and_are_not_cached(lcfg) -> None:
    c = FakeClient("{}", lcfg, stop_reason="refusal", cache=True)
    with pytest.raises(LLMRefusal):
        c.complete("s", "u")
    c.stop_reason = "max_tokens"
    with pytest.raises(LLMError):
        c.complete("s", "u")
    assert not list((c.cache_dir).rglob("*.json"))


def test_errors_propagate(lcfg) -> None:
    c = FakeClient(LLMError("mạng"), lcfg)
    with pytest.raises(LLMError):
        c.complete("s", "u")


def test_fake_script_list_and_callable() -> None:
    c = FakeClient(["a", "b"])
    assert [c.complete("s", str(i)).text for i in range(3)] == ["a", "b", "b"]
    c = FakeClient(lambda s, u: u.upper())
    assert c.complete("s", "abc").text == "ABC"


def test_make_client() -> None:
    cfg = load_config()
    assert isinstance(make_client(cfg), AnthropicClient)
    assert isinstance(make_client({"llm": {**cfg["llm"], "provider": "ollama"}}), OllamaClient)
    with pytest.raises(ValueError):
        make_client({"llm": {"provider": "nope"}})


# ---------------------------------------------------------------- Anthropic (SDK giả)
class _FakeMessages:
    def __init__(self, resp=None, exc=None) -> None:
        self.kwargs: dict | None = None
        self.resp, self.exc = resp, exc

    def create(self, **kw):
        self.kwargs = kw
        if self.exc:
            raise self.exc
        return self.resp


def _msg(text: str, stop: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=100,
                              cache_creation_input_tokens=0),
        model="claude-opus-5-5", stop_reason=stop)


def _anthropic(lcfg, monkeypatch, resp=None, exc=None, **over) -> tuple[AnthropicClient, _FakeMessages, _FakeMessages]:
    beta, plain = _FakeMessages(resp, exc), _FakeMessages(resp, exc)
    sdk = SimpleNamespace(messages=plain, beta=SimpleNamespace(messages=beta))
    c = AnthropicClient({"llm": {**lcfg["llm"], "model": "claude-opus-5-5", **over}})
    monkeypatch.setattr(c, "_sdk", lambda: sdk)
    return c, beta, plain


def test_anthropic_request_shape(lcfg, monkeypatch) -> None:
    c, beta, plain = _anthropic(lcfg, monkeypatch, resp=_msg('{"a": 1}'), fallbacks="default")
    r = c.complete("SYS", "USER", schema={"type": "object"})
    kw = beta.kwargs
    assert plain.kwargs is None and kw is not None
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["model"] == "claude-opus-5-5" and kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "medium",
                                   "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["messages"] == [{"role": "user", "content": "USER"}]
    for bad in ("temperature", "top_p", "top_k"):
        assert bad not in kw
    assert r.text == '{"a": 1}' and r.input_tokens == 110 and r.cache_read_tokens == 100
    assert r.output_tokens == 5 and not r.cached


def test_anthropic_without_fallbacks_uses_plain_endpoint(lcfg, monkeypatch) -> None:
    c, beta, plain = _anthropic(lcfg, monkeypatch, resp=_msg("x"), fallbacks=None)
    c.complete("s", "u")
    assert beta.kwargs is None and "betas" not in plain.kwargs and "output_config" in plain.kwargs


def test_anthropic_refusal_and_sdk_errors(lcfg, monkeypatch) -> None:
    c, *_ = _anthropic(lcfg, monkeypatch, resp=_msg("", stop="refusal"))
    with pytest.raises(LLMRefusal):
        c.complete("s", "u")
    c, *_ = _anthropic(lcfg, monkeypatch, exc=anthropic.AnthropicError("không có credential"))
    with pytest.raises(LLMError):
        c.complete("s", "u")


# ---------------------------------------------------------------- Ollama (HTTP giả)
def test_ollama(lcfg, monkeypatch) -> None:
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"message": {"content": '{"ok": true}'}, "prompt_eval_count": 7,
                               "eval_count": 3, "done": True}).encode()

    def fake_open(req, timeout):
        seen["body"] = json.loads(req.data)
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    c = OllamaClient(lcfg)
    r = c.complete("S", "U", schema={"type": "object"})
    assert r.text == '{"ok": true}' and (r.input_tokens, r.output_tokens) == (7, 3)
    assert seen["body"]["format"] == {"type": "object"} and seen["body"]["stream"] is False


def test_openai_compat_client(tmp_path: Path, monkeypatch) -> None:
    from llm.client import OpenAICompatClient
    lcfg = {"provider": "openai", "cache": False, "log_dir": None}
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "model": "gpt-6-luna(high)",
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 5},
            }).encode()

    def fake_open(req, timeout):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data)
        return _Resp()

    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "cx/gpt-6-luna(high)")
    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    c = OpenAICompatClient(lcfg)
    r = c.complete("S", "U", schema={"type": "object"})
    assert r.text == '{"ok": true}' and (r.input_tokens, r.output_tokens) == (11, 5)
    assert seen["url"] == "https://example.test/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "cx/gpt-6-luna(high)"
    assert seen["body"]["response_format"] == {"type": "json_object"}
