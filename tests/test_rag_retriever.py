"""Kiểm thử KBRetriever (FAISS) và tích hợp với LLMWeights."""
from __future__ import annotations

import json
from pathlib import Path

from llm.client import FakeClient
from llm.demo import SAMPLE_HISTORY, SAMPLE_REQUESTS, SAMPLE_RETRIEVED, SAMPLE_STATE
from rag import KBRetriever, load_kb_entries
from sim.config import load_config
from weights.llm_policy import LLMWeights, Retriever


def test_kb_retriever_finds_closest_state(tmp_path: Path) -> None:
    entries = [
        {"id": "kb-low", "description": "light load", "state": {"load_ratio": 0.4, "n_low_battery_sats": 0, "n_congested_links": 0},
         "best_weights": SAMPLE_RETRIEVED[0]["best_weights"]},
        {"id": "kb-bat", "description": "eclipse low battery", "state": {"load_ratio": 1.1, "n_low_battery_sats": 18, "n_congested_links": 10},
         "best_weights": SAMPLE_RETRIEVED[0]["best_weights"]},
        {"id": "kb-cong", "description": "heavy congestion", "state": {"load_ratio": 1.5, "n_low_battery_sats": 0, "n_congested_links": 30},
         "best_weights": SAMPLE_RETRIEVED[0]["best_weights"]},
    ]
    p = tmp_path / "kb.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

    loaded = load_kb_entries(tmp_path)
    assert len(loaded) == 3

    ret = KBRetriever.from_dir(tmp_path)
    assert isinstance(ret, Retriever)

    got = ret.retrieve({"load_ratio": 1.05, "n_low_battery_sats": 16, "n_congested_links": 11}, k=2)
    assert len(got) == 2
    assert got[0]["id"] == "kb-bat"


def test_kb_retriever_empty_dir(tmp_path: Path) -> None:
    ret = KBRetriever.from_dir(tmp_path)
    assert ret.retrieve(SAMPLE_STATE, k=3) == []


def test_llm_weights_with_kb_retriever() -> None:
    cfg = load_config()
    ret = KBRetriever(SAMPLE_RETRIEVED)
    resp = json.dumps({"rationale": "ok", "weights": SAMPLE_RETRIEVED[0]["best_weights"]})
    pol = LLMWeights(cfg, FakeClient(resp), use_rag=True, retriever=ret)
    w, info = pol.decide(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY)
    assert not info["fallback"]
    assert info["retrieved_ids"] == ["kb-0017"]
    assert "delay_sensitive" in w
