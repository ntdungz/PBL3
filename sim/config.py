"""Đọc config YAML: default.yaml + (tùy chọn) file thí nghiệm + dict ghi đè, trộn sâu."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def deep_merge(base: dict, over: dict) -> dict:
    """Trộn `over` vào bản sao của `base` (dict lồng nhau được trộn, giá trị khác bị thay)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """default.yaml ← file `path` (nếu có, chỉ chứa khóa cần đổi) ← `overrides`."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return deep_merge(cfg, overrides or {})
