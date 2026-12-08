"""Rào chắn cho đầu ra LLM.

`parse_decision(text, cfg) -> (weights | None, queue_priority | None, errors)`:
- Lấy khối JSON đầu tiên hợp lệ trong `text` (chịu được chữ thừa, khối ```json```).
- Trọng số: dạng `{"weights": {...}}` (hoặc bản thân object nếu có đủ 3 khóa dịch vụ). Kiểm tra
  bằng `weights.base.check_weights`; lỗi ⇒ weights = None (tầng trên fallback FixedWeights).
  Hợp lệ ⇒ `normalize_weights` (chiếu về Σ = 1, [w_min, w_max]).
- `queue_priority` (không bắt buộc): đúng 3 dịch vụ, số nguyên trong [0, n_classes − 1]. Sai ⇒ chỉ
  bỏ phần ưu tiên (engine dùng config), vẫn giữ trọng số, và ghi lỗi.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from core.types import SERVICE_TYPES, Weights
from weights.base import check_weights, normalize_weights

__all__ = ["Decision", "extract_json", "parse_decision", "parse_decision_full",
           "parse_queue_priority", "n_priority_classes", "as_int"]

DEFAULT_N_CLASSES = 3


@dataclass
class Decision:
    weights: Weights | None
    queue_priority: dict[str, int] | None
    errors: list[str] = field(default_factory=list)
    rationale: str = ""
    obj: dict | None = None


def n_priority_classes(cfg: dict) -> int:
    """Số lớp ưu tiên hàng đợi: queue.priority.n_classes, mặc định 3."""
    qp = (cfg.get("queue") or {}).get("priority")
    if isinstance(qp, dict) and qp.get("n_classes") is not None:
        return int(qp["n_classes"])
    return DEFAULT_N_CLASSES


def extract_json(text: str, prefer_key: str | None = None) -> dict | None:
    """Object JSON đầu tiên giải mã được trong `text` (ưu tiên object chứa `prefer_key`)."""
    if not isinstance(text, str):
        return None
    dec = json.JSONDecoder()
    found: list[dict] = []
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            if prefer_key is None or prefer_key in obj:
                return obj
            found.append(obj)
            i = text.find("{", end)
        else:
            i = text.find("{", i + 1)
    return found[0] if found else None


def as_int(v: object) -> int | None:
    """Số nguyên thật (không phải bool); float có giá trị nguyên (vd. 1.0) cũng chấp nhận."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    return None


def parse_queue_priority(qp: object, n_classes: int) -> tuple[dict[str, int] | None, list[str]]:
    if qp is None:
        return None, []
    if not isinstance(qp, dict):
        return None, ["queue_priority không phải object"]
    errs: list[str] = []
    extra = set(qp) - set(SERVICE_TYPES)
    if extra:
        errs.append(f"queue_priority có khóa lạ: {sorted(extra)}")
    out: dict[str, int] = {}
    for s in SERVICE_TYPES:
        if s not in qp:
            errs.append(f"queue_priority thiếu {s}")
            continue
        v = as_int(qp[s])
        if v is None:
            errs.append(f"queue_priority.{s} = {qp[s]!r} không phải số nguyên")
        elif not 0 <= v < n_classes:
            errs.append(f"queue_priority.{s} = {v} ngoài [0, {n_classes - 1}]")
        else:
            out[s] = v
    return (None, errs) if errs else (out, [])


def parse_decision_full(text: str, cfg: dict) -> Decision:
    obj = extract_json(text, prefer_key="weights")
    if obj is None:
        return Decision(None, None, ["không tìm thấy JSON hợp lệ trong phản hồi"])
    rationale = obj.get("rationale") or obj.get("reasoning") or ""
    rationale = rationale if isinstance(rationale, str) else str(rationale)
    w = obj.get("weights")
    if w is None and all(s in obj for s in SERVICE_TYPES):
        w = {s: obj[s] for s in SERVICE_TYPES}
    if w is None:
        return Decision(None, None, ["thiếu khóa 'weights'"], rationale, obj)
    errs = check_weights(w)
    if isinstance(w, dict):
        extra = set(w) - set(SERVICE_TYPES)
        if extra:
            errs.append(f"weights có loại dịch vụ lạ: {sorted(extra)}")
    if errs:
        return Decision(None, None, errs, rationale, obj)
    weights = normalize_weights(w, cfg)
    qp, qerrs = parse_queue_priority(obj.get("queue_priority"), n_priority_classes(cfg))
    return Decision(weights, qp, qerrs, rationale, obj)


def parse_decision(text: str, cfg: dict) -> tuple[Weights | None, dict | None, list[str]]:
    d = parse_decision_full(text, cfg)
    return d.weights, d.queue_priority, d.errors
