"""Intent: câu yêu cầu tự nhiên → ServiceRequest.

- `IntentParser(cfg, client, cities, few_shot)`: `.parse(text)` / `.parse_many(texts)`;
  `parse_request(text, cfg, client, few_shot=..., cities=...)` là hàm bọc.
  Model trả JSON {src, dst, service, rate_mbps, max_delay_ms, priority}; src/dst bị ràng buộc vào
  danh sách trạm (enum trong schema) và còn được đối chiếu lại bằng `CityResolver`.
  priority = 0 khi yêu cầu khẩn cấp (cứu hộ, y tế, thiên tai...), ngược lại null.
- Guardrails: thành phố lạ, src == dst, dịch vụ sai, số âm/không hữu hạn, lớp ưu tiên ngoài
  khoảng ⇒ lỗi ⇒ trả None.
- `annotate_flows(flows, texts, parser, fields=None)`: bản sao các luồng với request đã parse
  (gọi TRƯỚC run_simulation, vì engine không import llm/).
- `evaluate_intents(pairs)`: độ chính xác kiểu STR-Agent (đúng cả src, dst, service), theo dịch vụ,
  và precision/recall của nhãn khẩn cấp.
- Định dạng dữ liệu `data/intents/*.jsonl`: xem `load_intents`.
"""
from __future__ import annotations

import dataclasses
import json
import math
import unicodedata
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from core.types import SERVICE_TYPES, Flow, ServiceRequest
from llm.client import LLMClient, LLMError
from llm.guardrails import as_int, extract_json, n_priority_classes

__all__ = ["CityResolver", "IntentParser", "parse_request", "validate_intent", "annotate_flows",
           "evaluate_intents", "load_intents", "intent_schema", "build_intent_system_prompt",
           "FEW_SHOT_EXAMPLES"]

# Ví dụ few-shot (tên thành phố theo danh sách trạm top_100 của Hypatia). Ví dụ nào có thành phố
# không nằm trong danh sách trạm hiện tại sẽ bị bỏ.
FEW_SHOT_EXAMPLES: list[tuple[str, dict]] = [
    ("Set up a video call between Tokyo and Delhi, latency must stay under 80 ms.",
     {"src": "Tokyo", "dst": "Delhi", "service": "delay_sensitive", "rate_mbps": 2,
      "max_delay_ms": 80, "priority": None}),
    ("Cần truyền 20 Mbps dữ liệu ảnh vệ tinh từ Shanghai về São Paulo, không được mất gói.",
     {"src": "Shanghai", "dst": "São-Paulo", "service": "bandwidth_sensitive", "rate_mbps": 20,
      "max_delay_ms": None, "priority": None}),
    ("Sync some log files from Mumbai to New York whenever there is capacity.",
     {"src": "Mumbai-(Bombay)", "dst": "New-York-Newark", "service": "best_effort",
      "rate_mbps": 5, "max_delay_ms": None, "priority": None}),
    ("KHẨN CẤP: đội cứu hộ động đất ở Dhaka cần kênh thoại ổn định tới Cairo ngay.",
     {"src": "Dhaka", "dst": "Al-Qahirah-(Cairo)", "service": "delay_sensitive", "rate_mbps": 2,
      "max_delay_ms": 100, "priority": 0}),
    ("Hospital in Karachi streaming a remote surgery feed to Beijing, 20 Mbps, lives at stake.",
     {"src": "Karachi", "dst": "Beijing", "service": "bandwidth_sensitive", "rate_mbps": 20,
      "max_delay_ms": None, "priority": 0}),
]


# =============================================================== thành phố
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = "".join(ch if ch.isalnum() else " " for ch in s)
    return " ".join(s.split())


class CityResolver:
    """Đối chiếu tên thành phố tự do với danh sách trạm (bỏ dấu, không phân biệt hoa thường,
    chấp nhận tên trong ngoặc như 'Bombay', 'Cairo', và tiền tố duy nhất như 'New York')."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = list(names)
        self._alias: dict[str, set[str]] = {}
        for n in self.names:
            base = n.split("-(")[0]
            aliases = {_norm(n), _norm(base)}
            if "(" in n:
                aliases.add(_norm(n[n.index("(") + 1: n.rindex(")") if ")" in n else None]))
            for a in aliases:
                if a:
                    self._alias.setdefault(a, set()).add(n)

    def resolve(self, name: object) -> str | None:
        if not isinstance(name, str) or not name.strip():
            return None
        if name in self.names:
            return name
        q = _norm(name)
        hit = self._alias.get(q)
        if hit and len(hit) == 1:
            return next(iter(hit))
        pref = {n for a, ns in self._alias.items() if a.startswith(q + " ") for n in ns}
        return next(iter(pref)) if len(pref) == 1 else None


# =============================================================== prompt + schema
def intent_schema(cities: Sequence[str], n_classes: int) -> dict:
    nullable = lambda t: {"anyOf": [{"type": t}, {"type": "null"}]}  # noqa: E731
    return {"type": "object", "additionalProperties": False,
            "required": ["src", "dst", "service", "rate_mbps", "max_delay_ms", "priority"],
            "properties": {"src": {"type": "string", "enum": list(cities)},
                           "dst": {"type": "string", "enum": list(cities)},
                           "service": {"type": "string", "enum": list(SERVICE_TYPES)},
                           "rate_mbps": {"type": "number"},
                           "max_delay_ms": nullable("number"),
                           "priority": nullable("integer")}}


def _examples(resolver: CityResolver) -> list[tuple[str, dict]]:
    return [(t, a) for t, a in FEW_SHOT_EXAMPLES
            if resolver.resolve(a["src"]) == a["src"] and resolver.resolve(a["dst"]) == a["dst"]]


def build_intent_system_prompt(cfg: dict, cities: Sequence[str], few_shot: bool = False) -> str:
    sv = cfg["traffic"]["services"]
    ds, bw, be = sv["delay_sensitive"], sv["bandwidth_sensitive"], sv["best_effort"]
    txt = f"""You convert one network service request (English or Vietnamese) for a LEO satellite network into JSON.

Fields:
- src, dst: the source and destination ground stations, written exactly as in the station list below (pick the station of the city meant; src != dst).
- service: "delay_sensitive" (interactive or real-time: voice, video calls, control, gaming; default {ds['rate_mbps']} Mbps, max delay {ds.get('max_delay_ms')} ms), "bandwidth_sensitive" (large or sustained transfers that must not lose data: video streams, imagery, backups with a deadline; default {bw['rate_mbps']} Mbps), or "best_effort" (no stated quality need: bulk sync, email, updates, "whenever possible"; default {be['rate_mbps']} Mbps).
- rate_mbps: the stated rate in Mbps (convert units), else the service default.
- max_delay_ms: the stated latency bound in ms; for delay_sensitive without one use {ds.get('max_delay_ms')}; otherwise null.
- priority: 0 if the request is an emergency (rescue, medical, disaster, public safety, lives at risk); otherwise null. Urgent wording about ordinary business is not an emergency.

Station list: {", ".join(cities)}

Reply with the JSON object only."""
    if few_shot:
        ex = "\n".join(f"Request: {t}\nJSON: {json.dumps(a, ensure_ascii=False)}"
                       for t, a in _examples(CityResolver(cities)))
        txt += f"\n\nExamples:\n{ex}"
    return txt


# =============================================================== guardrails
def _pos_number(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) and v > 0 else None


def validate_intent(obj: object, resolver: CityResolver, cfg: dict,
                    text: str | None = None) -> tuple[ServiceRequest | None, list[str]]:
    if not isinstance(obj, dict):
        return None, ["không có JSON object"]
    errs: list[str] = []
    src, dst = resolver.resolve(obj.get("src")), resolver.resolve(obj.get("dst"))
    if src is None:
        errs.append(f"src không có trong danh sách trạm: {obj.get('src')!r}")
    if dst is None:
        errs.append(f"dst không có trong danh sách trạm: {obj.get('dst')!r}")
    if src is not None and src == dst:
        errs.append("src trùng dst")
    service = obj.get("service")
    if service not in SERVICE_TYPES:
        errs.append(f"service không hợp lệ: {service!r}")
    rate = obj.get("rate_mbps")
    if rate is None and service in SERVICE_TYPES:
        rate = cfg["traffic"]["services"][service]["rate_mbps"]
    rate_v = _pos_number(rate)
    if rate_v is None:
        errs.append(f"rate_mbps không hợp lệ: {rate!r}")
    md = obj.get("max_delay_ms")
    md_v = None
    if md is not None:
        md_v = _pos_number(md)
        if md_v is None:
            errs.append(f"max_delay_ms không hợp lệ: {md!r}")
    pr = obj.get("priority")
    pr_v = None
    if pr is not None:
        pr_v = as_int(pr)
        if pr_v is None or not 0 <= pr_v < n_priority_classes(cfg):
            errs.append(f"priority không hợp lệ: {pr!r}")
    if errs:
        return None, errs
    return ServiceRequest(src=src, dst=dst, service=service, rate_mbps=rate_v,
                          max_delay_ms=md_v, raw_text=text, priority=pr_v), []


# =============================================================== parser
class IntentParser:
    """Phân tích câu yêu cầu bằng LLM; cache nằm ở client (đĩa) và trong bộ nhớ theo câu."""

    def __init__(self, cfg: dict, client: LLMClient, cities: Sequence[str] | None = None, *,
                 few_shot: bool = False) -> None:
        if cities is None:
            from topology import load_topology
            cities = load_topology(cfg).gs_names
        self.cfg, self.client, self.few_shot = cfg, client, few_shot
        self.cities = list(cities)
        self.resolver = CityResolver(self.cities)
        self.system = build_intent_system_prompt(cfg, self.cities, few_shot)
        ic = (cfg.get("llm") or {}).get("intent") or {}
        self.schema = (intent_schema(self.cities, n_priority_classes(cfg))
                       if (cfg.get("llm") or {}).get("structured_output", True) else None)
        self.max_workers = int(ic.get("max_workers", 4))
        self.max_text_chars = int(ic.get("max_text_chars", 1000))
        self._memo: dict[str, tuple[ServiceRequest | None, list[str]]] = {}

    def parse(self, text: str) -> tuple[ServiceRequest | None, list[str]]:
        if text in self._memo:
            return self._memo[text]
        if not isinstance(text, str) or not text.strip():
            return None, ["câu yêu cầu rỗng"]
        user = f"Request: {text.strip()[: self.max_text_chars]}"
        try:
            resp = self.client.complete(self.system, user, schema=self.schema)
        except LLMError as e:
            return None, [f"{type(e).__name__}: {e}"]       # lỗi mạng: không memo, lần sau thử lại
        out = validate_intent(extract_json(resp.text), self.resolver, self.cfg, text)
        self._memo[text] = out
        return out

    def parse_many(self, texts: Iterable[str]) -> list[tuple[ServiceRequest | None, list[str]]]:
        """Parse theo lô (song song tối đa llm.intent.max_workers, bỏ trùng)."""
        texts = list(texts)
        uniq = [t for t in dict.fromkeys(texts) if t not in self._memo]
        if self.max_workers > 1 and len(uniq) > 1:
            with ThreadPoolExecutor(self.max_workers) as ex:
                list(ex.map(self.parse, uniq))
        else:
            for t in uniq:
                self.parse(t)
        return [self._memo.get(t) or self.parse(t) for t in texts]


def parse_request(text: str, cfg: dict, client: LLMClient, *, few_shot: bool = False,
                  cities: Sequence[str] | None = None) -> tuple[ServiceRequest | None, list[str]]:
    return IntentParser(cfg, client, cities, few_shot=few_shot).parse(text)


# =============================================================== gán cho luồng
def annotate_flows(flows: list[Flow], texts: Sequence[str | None] | dict[int, str],
                   parser: IntentParser, fields: Sequence[str] | None = None) -> list[Flow]:
    """Bản sao `flows`; luồng có câu yêu cầu (texts theo vị trí, hoặc dict flow_id → câu) được
    thay request bằng kết quả parse. `fields` (vd. ("priority",)) = chỉ lấy các trường đó, còn lại
    giữ của luồng gốc; None = lấy cả request. Parse lỗi ⇒ giữ request gốc, chỉ gắn raw_text.
    Lưu ý: đổi rate_mbps thì thời gian sống của luồng (size_mb / rate) cũng đổi."""
    if isinstance(texts, dict):
        tx = [texts.get(f.id) for f in flows]
    else:
        if len(texts) != len(flows):
            raise ValueError("texts phải dài bằng flows (hoặc là dict flow_id → câu)")
        tx = list(texts)
    results = dict(zip([t for t in tx if t], parser.parse_many([t for t in tx if t])))
    out: list[Flow] = []
    for f, t in zip(flows, tx):
        if not t:
            out.append(dataclasses.replace(f, request=dataclasses.replace(f.request)))
            continue
        req, _ = results[t]
        if req is None:
            new = dataclasses.replace(f.request, raw_text=t)
        elif fields is None:
            new = dataclasses.replace(req)
        else:
            new = dataclasses.replace(f.request, raw_text=t,
                                      **{k: getattr(req, k) for k in fields})
        out.append(dataclasses.replace(f, request=new))
    return out


# =============================================================== đánh giá
def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def evaluate_intents(pairs: Iterable[tuple[ServiceRequest | None, ServiceRequest]]) -> dict:
    """pairs: (dự đoán hoặc None nếu parse lỗi, nhãn đúng). Đúng = đúng cả src, dst, service."""
    n = ok = fails = 0
    field_ok = {"src": 0, "dst": 0, "service": 0}
    per = {s: {"n": 0, "correct": 0} for s in SERVICE_TYPES}
    tp = fp = fn = tn = 0
    for pred, gold in pairs:
        n += 1
        per[gold.service]["n"] += 1
        if pred is None:
            fails += 1
        else:
            hits = {k: getattr(pred, k) == getattr(gold, k) for k in field_ok}
            for k, h in hits.items():
                field_ok[k] += h
            if all(hits.values()):
                ok += 1
                per[gold.service]["correct"] += 1
        p_urg = pred is not None and pred.priority == 0
        g_urg = gold.priority == 0
        tp += p_urg and g_urg
        fp += p_urg and not g_urg
        fn += (not p_urg) and g_urg
        tn += (not p_urg) and not g_urg
    prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    return {"n": n, "accuracy": _ratio(ok, n), "parse_failures": fails,
            "field_accuracy": {k: _ratio(v, n) for k, v in field_ok.items()},
            "per_service": {s: {"n": d["n"], "accuracy": _ratio(d["correct"], d["n"])}
                            for s, d in per.items()},
            "urgent": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                       "precision": prec, "recall": rec, "f1": f1}}


def load_intents(path: str | Path, verified_only: bool = False) -> list[tuple[str, ServiceRequest]]:
    """Đọc data/intents/*.jsonl: mỗi dòng {"id", "text", "label": {src, dst, service, rate_mbps,
    max_delay_ms, priority}, "verified": bool, "source": "llm_draft" | "human"}."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if verified_only and not d.get("verified", False):
            continue
        lb = d["label"]
        out.append((d["text"], ServiceRequest(
            src=lb["src"], dst=lb["dst"], service=lb["service"],
            rate_mbps=float(lb.get("rate_mbps") or 0.0), max_delay_ms=lb.get("max_delay_ms"),
            raw_text=d["text"], priority=lb.get("priority"))))
    return out
