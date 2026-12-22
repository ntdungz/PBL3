"""Client LLM: giao diện chung, cache trên đĩa, log JSONL.

- `LLMClient.complete(system, user, schema=None) -> LLMResponse` (giao diện gốc trả `str`; ở đây trả
  dataclass có `.text`, các trường còn lại phục vụ đo thời gian/token).
- Cache theo hash của (provider, model, effort, max_tokens, system, user, schema). Cache hit trả
  `latency_ms` GỐC đã lưu kèm `cached=True`, để "thời gian ra quyết định" không bị sai khi chạy lại.
  Chỉ phản hồi thành công (stop_reason bình thường) mới được ghi cache.
- Mỗi lời gọi (kể cả cache hit và lỗi) ghi một dòng vào `{log_dir}/llm_calls.jsonl`.
- Lỗi mạng / timeout / refusal / bị cắt do max_tokens ⇒ ném `LLMError` (hoặc lớp con) để tầng
  trên fallback. Không bao giờ ghi khóa API ra log.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

__all__ = ["LLMResponse", "LLMError", "LLMRefusal", "LLMClient", "AnthropicClient",
           "OllamaClient", "OpenAICompatClient", "FakeClient", "make_client", "llm_cfg"]

FALLBACK_BETA = "server-side-fallback-2026-07-01"   # cần cho fallbacks: "default"
OK_STOP = {"end_turn", "stop_sequence", "stop", None}


@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cached: bool
    model: str
    stop_reason: str | None
    cache_read_tokens: int = 0     # token đọc từ prompt cache phía API (đã tính trong input_tokens)
    key: str = ""                  # hash cache của lời gọi


class LLMError(RuntimeError):
    """Gọi LLM thất bại (mạng, timeout, HTTP, phản hồi bị cắt...). Tầng trên fallback."""


class LLMRefusal(LLMError):
    """Model từ chối (stop_reason = refusal), kể cả sau fallback phía server."""


def llm_cfg(cfg: dict) -> dict:
    """Mục `llm` của config (chấp nhận cả cfg đầy đủ lẫn riêng mục llm)."""
    return cfg["llm"] if "llm" in cfg and isinstance(cfg["llm"], dict) else cfg


class LLMClient(ABC):
    """Lớp cơ sở: cache + log; lớp con chỉ cài `_call`."""

    provider: str = "base"

    def __init__(self, cfg: dict, *, model: str | None = None, cache: bool | None = None) -> None:
        c = llm_cfg(cfg)
        self.c = c
        self.model = model or str(c.get("model", "unknown"))
        self.effort = c.get("effort")
        self.max_tokens = int(c.get("max_tokens", 8000))
        self.timeout_s = float(c.get("timeout_s", 60))
        self.max_retries = int(c.get("max_retries", 2))
        self.use_cache = bool(c.get("cache", True)) if cache is None else cache
        self.cache_dir = Path(c.get("cache_dir", "llm_cache"))
        self.log_dir = Path(c["log_dir"]) if c.get("log_dir") else None
        self.log_text = bool(c.get("log_text", True))
        self.n_calls = 0          # số lời gọi thật (không tính cache hit)

    # ------------------------------------------------------------ cache
    def cache_key(self, system: str, user: str, schema: dict | None = None) -> str:
        payload = {"provider": self.provider, "model": self.model, "effort": self.effort,
                   "max_tokens": self.max_tokens, "system": system, "user": user,
                   "schema": schema, **self._extra_key()}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False)
                              .encode("utf-8")).hexdigest()

    def _extra_key(self) -> dict:
        return {}

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> LLMResponse | None:
        p = self._cache_path(key)
        if not (self.use_cache and p.exists()):
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            r = LLMResponse(**d["response"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        r.cached, r.key = True, key
        return r

    def _cache_put(self, key: str, r: LLMResponse, system: str, user: str) -> None:
        if not self.use_cache:
            return
        p = self._cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        d = {"key": key, "provider": self.provider, "created": _now(),
             "response": {**asdict(r), "cached": False}, "system": system, "user": user}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    # ------------------------------------------------------------ log
    def _log(self, key: str, system: str, user: str, r: LLMResponse | None,
             error: str | None = None) -> None:
        if self.log_dir is None:
            return
        rec = {"time": _now(), "key": key, "provider": self.provider, "model": self.model,
               "effort": self.effort, "cached": bool(r and r.cached), "error": error,
               "len_system": len(system), "len_user": len(user)}
        if r is not None:
            rec.update(served_by=r.model, latency_ms=round(r.latency_ms, 1),
                       input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                       cache_read_tokens=r.cache_read_tokens, stop_reason=r.stop_reason,
                       len_response=len(r.text))
        if self.log_text:
            rec.update(system=system, user=user, response=r.text if r else None)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_dir / "llm_calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------ API
    def complete(self, system: str, user: str, schema: dict | None = None) -> LLMResponse:
        """Gọi model (hoặc trả từ cache). `schema`: JSON schema cho structured output (tùy chọn)."""
        key = self.cache_key(system, user, schema)
        hit = self._cache_get(key)
        if hit is not None:
            self._log(key, system, user, hit)
            return hit
        t0 = time.perf_counter()
        try:
            r = self._call(system, user, schema)
        except LLMError as e:
            self._log(key, system, user, None, error=f"{type(e).__name__}: {e}")
            raise
        self.n_calls += 1
        if not r.latency_ms:
            r.latency_ms = (time.perf_counter() - t0) * 1e3
        r.key, r.cached = key, False
        if r.stop_reason == "refusal":
            self._log(key, system, user, r, error="refusal")
            raise LLMRefusal(f"model từ chối ({r.model})")
        if r.stop_reason not in OK_STOP:
            self._log(key, system, user, r, error=f"stop_reason={r.stop_reason}")
            raise LLMError(f"phản hồi không hoàn chỉnh: stop_reason={r.stop_reason}")
        self._cache_put(key, r, system, user)
        self._log(key, system, user, r)
        return r

    @abstractmethod
    def _call(self, system: str, user: str, schema: dict | None) -> LLMResponse:
        """Gọi thật; trả LLMResponse (latency_ms = 0 để lớp cơ sở tự đo)."""


# =============================================================== Anthropic
class AnthropicClient(LLMClient):
    """Claude qua SDK `anthropic` (credential: ANTHROPIC_API_KEY hoặc profile `ant auth login`).

    claude-opus-5-5: thinking luôn bật (gửi adaptive), độ sâu qua output_config.effort, không
    temperature/prefill. JSON qua output_config.format khi có schema. Refusal: bật fallbacks phía
    server (llm.fallbacks, mặc định "default"); retry/timeout do SDK lo (max_retries, timeout_s)."""

    provider = "anthropic"

    def __init__(self, cfg: dict, **kw) -> None:
        super().__init__(cfg, **kw)
        self.fallbacks = self.c.get("fallbacks", "default")
        self.prompt_caching = bool(self.c.get("prompt_caching", True))
        self._client = None

    def _extra_key(self) -> dict:
        return {"fallbacks": self.fallbacks}

    def _sdk(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(timeout=self.timeout_s, max_retries=self.max_retries)
        return self._client

    def _call(self, system: str, user: str, schema: dict | None) -> LLMResponse:
        import anthropic
        sys_block: dict = {"type": "text", "text": system}
        if self.prompt_caching:
            sys_block["cache_control"] = {"type": "ephemeral"}
        output_config: dict = {}
        if self.effort:
            output_config["effort"] = self.effort
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs: dict = dict(model=self.model, max_tokens=self.max_tokens, system=[sys_block],
                            messages=[{"role": "user", "content": user}],
                            thinking={"type": "adaptive"})
        if output_config:
            kwargs["output_config"] = output_config
        t0 = time.perf_counter()
        try:
            client = self._sdk()
            if self.fallbacks:
                msg = client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks=self.fallbacks,
                                                  **kwargs)
            else:
                msg = client.messages.create(**kwargs)
        except anthropic.APITimeoutError as e:
            raise LLMError(f"timeout sau {self.timeout_s}s (đã retry {self.max_retries} lần)") from e
        except anthropic.AuthenticationError as e:
            raise LLMError("thiếu/sai credential (ant auth login hoặc ANTHROPIC_API_KEY)") from e
        except anthropic.RateLimitError as e:
            raise LLMError("rate limit (đã retry)") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"HTTP {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"lỗi kết nối: {e}") from e
        except anthropic.AnthropicError as e:      # vd. không tìm thấy credential khi tạo client
            raise LLMError(f"{type(e).__name__}: {e}") from e
        latency = (time.perf_counter() - t0) * 1e3
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        u = msg.usage
        cache_read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
        cache_new = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
        return LLMResponse(text=text, latency_ms=latency,
                           input_tokens=int(u.input_tokens or 0) + cache_read + cache_new,
                           output_tokens=int(u.output_tokens or 0), cached=False,
                           model=str(msg.model), stop_reason=msg.stop_reason,
                           cache_read_tokens=cache_read)


# =============================================================== Ollama
class OllamaClient(LLMClient):
    """Model local qua REST /api/chat của Ollama (urllib, không thêm thư viện)."""

    provider = "ollama"

    def __init__(self, cfg: dict, **kw) -> None:
        c = llm_cfg(cfg)
        super().__init__(cfg, model=kw.pop("model", None) or c.get("ollama_model", "llama3.1"), **kw)
        self.url = str(c.get("ollama_url", "http://localhost:11434")).rstrip("/")
        self.effort = None

    def _call(self, system: str, user: str, schema: dict | None) -> LLMResponse:
        body = {"model": self.model, "stream": False, "format": schema if schema else "json",
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "options": {"num_predict": self.max_tokens}}
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        last: Exception | None = None
        t0 = time.perf_counter()
        for _ in range(self.max_retries + 1):      # không có SDK nên tự retry
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    d = json.loads(resp.read().decode("utf-8"))
                break
            except (urllib.error.URLError, TimeoutError, ValueError) as e:
                last = e
        else:
            raise LLMError(f"Ollama lỗi: {last}")
        return LLMResponse(text=d.get("message", {}).get("content", ""),
                           latency_ms=(time.perf_counter() - t0) * 1e3,
                           input_tokens=int(d.get("prompt_eval_count", 0)),
                           output_tokens=int(d.get("eval_count", 0)), cached=False,
                           model=self.model, stop_reason="stop" if d.get("done", True) else "length")


# =============================================================== OpenAI-compatible
class OpenAICompatClient(LLMClient):
    """Client cho endpoint chuẩn OpenAI /v1/chat/completions (đọc OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL)."""

    provider = "openai"

    def __init__(self, cfg: dict, **kw) -> None:
        load_dotenv(override=False)
        c = llm_cfg(cfg)
        model = kw.pop("model", None) or os.environ.get("OPENAI_MODEL") or c.get("openai_model") or c.get("model")
        super().__init__(cfg, model=model, **kw)
        self.base_url = str(
            c.get("openai_base_url") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.effort = None

    def _extra_key(self) -> dict:
        return {"base_url": self.base_url}

    def _call(self, system: str, user: str, schema: dict | None) -> LLMResponse:
        if not self.api_key:
            raise LLMError("thiếu OPENAI_API_KEY")
        body: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": self.max_tokens,
            "stream": False,      # một số proxy mặc định trả SSE nếu không ghi rõ
        }
        if schema is not None:
            body["response_format"] = {"type": "json_object"}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(body).encode("utf-8"), headers=headers)
        last: Exception | None = None
        t0 = time.perf_counter()
        for _ in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    d = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", errors="replace")[:200]
                except Exception:
                    pass
                last = LLMError(f"HTTP {e.code}: {detail}")
                if e.code in (400, 401, 403, 404):
                    raise last from e
            except (urllib.error.URLError, TimeoutError, ValueError) as e:
                last = e
        else:
            raise LLMError(f"OpenAI API lỗi: {last}")
        choices = d.get("choices") or []
        if not choices:
            raise LLMError("OpenAI API trả về choices rỗng")
        msg = choices[0].get("message") or {}
        usage = d.get("usage") or {}
        return LLMResponse(
            text=str(msg.get("content") or ""),
            latency_ms=(time.perf_counter() - t0) * 1e3,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            cached=False,
            model=str(d.get("model") or self.model),
            stop_reason=choices[0].get("finish_reason"),
        )


# =============================================================== Fake (test)
class FakeClient(LLMClient):
    """Client giả cho test: `script` là chuỗi, danh sách chuỗi (lần lượt, lặp phần tử cuối),
    hàm (system, user) -> str, hoặc Exception (ném ra). Mặc định không cache, không log."""

    provider = "fake"

    def __init__(self, script: str | list | Callable[[str, str], str] | BaseException,
                 cfg: dict | None = None, *, latency_ms: float = 123.0,
                 stop_reason: str = "end_turn", cache: bool = False) -> None:
        c = dict(llm_cfg(cfg)) if cfg else {"log_dir": None}
        c["model"] = "fake"
        super().__init__(c, cache=cache)
        self.script = script
        self.fake_latency = latency_ms
        self.stop_reason = stop_reason
        self.calls: list[tuple[str, str, dict | None]] = []

    def _call(self, system: str, user: str, schema: dict | None) -> LLMResponse:
        self.calls.append((system, user, schema))
        s = self.script
        if isinstance(s, BaseException):
            raise s
        if callable(s):
            out = s(system, user)
        elif isinstance(s, list):
            out = s[min(len(self.calls) - 1, len(s) - 1)]
        else:
            out = s
        if isinstance(out, BaseException):
            raise out
        return LLMResponse(text=str(out), latency_ms=self.fake_latency,
                           input_tokens=(len(system) + len(user)) // 4,
                           output_tokens=len(str(out)) // 4, cached=False, model="fake",
                           stop_reason=self.stop_reason)


def make_client(cfg: dict) -> LLMClient:
    """Tạo client theo llm.provider (anthropic | ollama | openai)."""
    load_dotenv(override=False)
    p = str(llm_cfg(cfg).get("provider", "anthropic")).lower()
    if p == "anthropic":
        return AnthropicClient(cfg)
    if p == "ollama":
        return OllamaClient(cfg)
    if p == "openai":
        return OpenAICompatClient(cfg)
    raise ValueError(f"llm.provider không hỗ trợ: {p!r}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
