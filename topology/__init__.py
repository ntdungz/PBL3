"""Topo chòm sao theo thời gian. Dùng `load_topology(cfg)`; nguồn chọn qua `constellation.source`."""
from __future__ import annotations

from topology.common import TopologyData


def load_topology(cfg: dict, use_cache: bool = True) -> TopologyData:
    """Trả về TopologyData theo `cfg['constellation']['source']` (satgenpy | walker_fallback)."""
    source = cfg["constellation"].get("source", "satgenpy")
    if source == "satgenpy":
        from topology import hypatia_loader
        return hypatia_loader.load(cfg, use_cache=use_cache)
    if source == "walker_fallback":
        from topology import walker_fallback
        return walker_fallback.load(cfg, use_cache=use_cache)
    raise ValueError(f"constellation.source không hợp lệ: {source}")


__all__ = ["TopologyData", "load_topology"]
