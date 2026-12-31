"""Kiểm thử KNNWeights."""
from __future__ import annotations

import pytest

from llm.demo import SAMPLE_HISTORY, SAMPLE_REQUESTS, SAMPLE_STATE
from rag import KBRetriever
from sim.config import load_config
from weights.knn_policy import KNNWeights


def test_knn_weights_interpolates_closest_entries() -> None:
    cfg = load_config()
    items = [
        {
            "id": "kb-1",
            "state": {"load_ratio": 1.2, "n_failed_nodes": 10, "n_congested_links": 14},
            "best_weights": {
                "delay_sensitive": {"delay": 0.2, "congestion": 0.8},
                "bandwidth_sensitive": {"delay": 0.1, "congestion": 0.9},
                "best_effort": {"delay": 0.2, "congestion": 0.8},
            },
        },
        {
            "id": "kb-2",
            "state": {"load_ratio": 0.3, "n_failed_nodes": 0, "n_congested_links": 0},
            "best_weights": {
                "delay_sensitive": {"delay": 0.9, "congestion": 0.1},
                "bandwidth_sensitive": {"delay": 0.2, "congestion": 0.8},
                "best_effort": {"delay": 0.4, "congestion": 0.6},
            },
        },
    ]
    pol = KNNWeights(cfg, KBRetriever(items), top_k=1)
    w, info = pol.decide({**SAMPLE_STATE, "n_failed_nodes": 12}, SAMPLE_REQUESTS, SAMPLE_HISTORY)
    assert not info["fallback"]
    assert info["retrieved_ids"] == ["kb-1"]
    assert w["delay_sensitive"]["congestion"] == pytest.approx(0.8, abs=1e-6)


def test_knn_weights_empty_kb_falls_back() -> None:
    cfg = load_config()
    pol = KNNWeights(cfg, KBRetriever([]))
    w, info = pol.decide(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY)
    assert info["fallback"]
    assert info["retrieved_ids"] == []
    assert "delay_sensitive" in w
