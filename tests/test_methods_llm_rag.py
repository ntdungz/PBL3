"""Kiểm thử đăng ký GA-KNN và GA-LLM* trong experiments.methods."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.methods import METHODS, is_ga, make_method
from llm.client import FakeClient
from llm.demo import SAMPLE_HISTORY, SAMPLE_REQUESTS, SAMPLE_RETRIEVED, SAMPLE_STATE
from sim.config import deep_merge, load_config


def test_ga_knn_and_llm_methods_registered(tmp_path: Path, monkeypatch) -> None:
    kb = tmp_path / "kb.jsonl"
    kb.write_text(json.dumps(SAMPLE_RETRIEVED[0]) + "\n", encoding="utf-8")
    cfg = deep_merge(load_config(), {"rag": {"kb_dir": str(tmp_path)}})

    resp = json.dumps({"rationale": "ok", "weights": SAMPLE_RETRIEVED[0]["best_weights"]})
    monkeypatch.setattr("weights.llm_policy.make_client", lambda c: FakeClient(resp))

    for name in ("GA-KNN", "GA-LLM", "GA-LLM-Refl", "GA-LLM-RAG", "GA-Hybrid-KNN", "GA-Hybrid-LLM-RAG"):
        assert name in METHODS
        assert is_ga(name)
        router, pol = make_method(name, cfg, seed=1)
        assert pol is not None
        w, info = pol.decide(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY)
        assert not info["fallback"]
        assert "delay_sensitive" in w
