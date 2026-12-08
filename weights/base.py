"""Interface WeightPolicy và các hàm kiểm tra/chuẩn hóa trọng số.

Guardrails của LLM (llm/guardrails.py, làm sau) dùng lại `check_weights`,
`normalize_weights`, `default_weights`.
"""
from __future__ import annotations

import math

from core.types import SERVICE_TYPES, WEIGHT_KEYS, WeightPolicy, Weights

__all__ = ["WeightPolicy", "Weights", "check_weights", "normalize_weights", "normalize_one",
           "default_weights", "fill_missing"]


def check_weights(w: object) -> list[str]:
    """Danh sách lỗi (rỗng nếu hợp lệ): thiếu loại dịch vụ, thiếu khóa, giá trị không phải số
    hữu hạn ≥ 0, hoặc tổng bằng 0."""
    errs: list[str] = []
    if not isinstance(w, dict):
        return ["weights không phải dict"]
    for s in SERVICE_TYPES:
        ws = w.get(s)
        if not isinstance(ws, dict):
            errs.append(f"thiếu loại dịch vụ {s}")
            continue
        for k in WEIGHT_KEYS:
            v = ws.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errs.append(f"{s}.{k} thiếu hoặc không phải số")
            elif not math.isfinite(v) or v < 0:
                errs.append(f"{s}.{k} = {v} không hợp lệ")
        if not any(f"{s}." in e for e in errs) and sum(ws[k] for k in WEIGHT_KEYS) <= 0:
            errs.append(f"{s}: tổng trọng số bằng 0")
    return errs


def normalize_one(ws: dict[str, float], w_min: float, w_max: float) -> dict[str, float]:
    """Kẹp mỗi trọng số trong [w_min, w_max] sao cho tổng bằng 1.

    Đưa về tỉ lệ p_k = w_k / Σw, rồi chiếu Euclid lên {Σ = 1, w_min ≤ w_k ≤ w_max}:
    w_k = clip(p_k + τ, w_min, w_max) với τ tìm bằng chia đôi (Σ đơn điệu theo τ).
    Bộ trọng số đã hợp lệ thì giữ nguyên (τ = 0). Giá trị âm / không hữu hạn coi là 0;
    toàn 0 thì chia đều. Cần n·w_min ≤ 1 ≤ n·w_max."""
    n = len(WEIGHT_KEYS)
    if not (n * w_min <= 1.0 + 1e-12 and n * w_max >= 1.0 - 1e-12):
        raise ValueError(f"[w_min, w_max] = [{w_min}, {w_max}] không cho phép tổng bằng 1")
    x = []
    for k in WEIGHT_KEYS:
        v = float(ws.get(k, 0.0))
        x.append(v if math.isfinite(v) and v > 0 else 0.0)
    tot = sum(x)
    p = [v / tot for v in x] if tot > 0 else [1.0 / n] * n

    def total(tau: float) -> float:
        return sum(min(max(v + tau, w_min), w_max) for v in p)

    lo, hi = w_min - 1.0, w_max          # total(lo) = n·w_min ≤ 1 ≤ n·w_max = total(hi)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if total(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    out = [min(max(v + 0.5 * (lo + hi), w_min), w_max) for v in p]
    return dict(zip(WEIGHT_KEYS, out))


def normalize_weights(w: Weights, cfg: dict) -> Weights:
    """Áp `normalize_one` cho từng loại dịch vụ, với w_min/w_max từ cfg["weights"].
    Loại dịch vụ thiếu được lấy từ trọng số mặc định."""
    lo, hi = float(cfg["weights"]["w_min"]), float(cfg["weights"]["w_max"])
    full = fill_missing(w, cfg)
    return {s: normalize_one(full[s], lo, hi) for s in SERVICE_TYPES}


def default_weights(cfg: dict) -> Weights:
    """Bản sao của cfg["weights"]["default"]."""
    d = cfg["weights"]["default"]
    return {s: {k: float(d[s][k]) for k in WEIGHT_KEYS} for s in SERVICE_TYPES}


def fill_missing(w: Weights | None, cfg: dict) -> Weights:
    """Bổ sung loại dịch vụ / khóa còn thiếu bằng giá trị mặc định (không chuẩn hóa)."""
    out = default_weights(cfg)
    for s in SERVICE_TYPES:
        ws = (w or {}).get(s)
        if isinstance(ws, dict):
            for k in WEIGHT_KEYS:
                if k in ws:
                    out[s][k] = float(ws[k])
    return out

