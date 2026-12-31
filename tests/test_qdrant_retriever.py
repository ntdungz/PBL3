"""Kiểm thử QdrantRetriever (embedded disk & in-memory)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("qdrant_client")  # tùy chọn: pip install qdrant-client

from llm.demo import SAMPLE_RETRIEVED, SAMPLE_STATE
from rag.qdrant_store import QdrantRetriever
from sim.config import deep_merge, load_config
from weights.llm_policy import Retriever


def test_qdrant_retriever_embedded_disk(tmp_path: Path) -> None:
    entries = [
        {"id": "q-low", "description": "light", "state": {"load_ratio": 0.4, "n_failed_nodes": 0},
         "best_weights": SAMPLE_RETRIEVED[0]["best_weights"]},
        {"id": "q-fail", "description": "many failed nodes", "state": {"load_ratio": 1.1, "n_failed_nodes": 18},
         "best_weights": SAMPLE_RETRIEVED[0]["best_weights"]},
    ]
    db_dir = tmp_path / "qdrant_db"
    ret = QdrantRetriever(path=db_dir, collection="test_kb")
    assert isinstance(ret, Retriever)
    assert ret.index_items(entries) == 2
    ret.close()

    # Mở lại từ đĩa (persistent) và truy vấn
    ret2 = QdrantRetriever(path=db_dir, collection="test_kb")
    got = ret2.retrieve({"load_ratio": 1.05, "n_failed_nodes": 16}, k=1)
    assert len(got) == 1
    assert got[0]["id"] == "q-fail"
    ret2.close()


def test_qdrant_retriever_from_cfg_auto_ingests(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "kb.jsonl").write_text(json.dumps(SAMPLE_RETRIEVED[0]) + "\n", encoding="utf-8")
    cfg = deep_merge(load_config(), {
        "rag": {"index": "qdrant", "kb_dir": str(kb_dir), "qdrant_path": str(tmp_path / "qdb")},
    })
    ret = QdrantRetriever.from_cfg(cfg)
    got = ret.retrieve(SAMPLE_STATE, k=1)
    assert len(got) == 1
    assert got[0]["id"] == "kb-0017"
