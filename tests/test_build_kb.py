"""Kiểm thử script chưng cất kho kinh nghiệm ngoại tuyến experiments.build_kb."""
from __future__ import annotations

from experiments.build_kb import WEIGHT_CANDIDATES, build_kb_entries
from sim.config import deep_merge, load_config


def test_build_kb_entries_smoke() -> None:
    cfg = deep_merge(load_config("configs/experiments/core_leo.yaml"), {
        "sim": {"duration_s": 40, "decision_epoch_s": 20},
        "ga": {"population": 10, "generations": 5},
    })
    cands = {"default": WEIGHT_CANDIDATES["default"], "energy90": WEIGHT_CANDIDATES["energy90"]}
    entries = build_kb_entries(cfg, loads=[1.0], seeds=[101], candidates=cands)
    assert len(entries) == 2
    for e in entries:
        assert {"id", "description", "state", "best_weights", "metrics"} <= set(e)
        assert "delay_sensitive" in e["best_weights"]
