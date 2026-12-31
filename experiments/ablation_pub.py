"""Bóc tách thành phần của GA-LLM-RAG (kịch bản pub_ablation: Telesat, tải 4, hỏng vệ tinh hai giai đoạn).

    .venv/bin/python -m experiments.ablation_pub [--workers 12]

Năm biến thể × seed 1-3 → results/pub_ablation/pub_ablation/<biến thể>/load4_seed<s>.json
"""
from __future__ import annotations

from experiments.sweep import run_specs            # import trước numpy: đặt OMP_NUM_THREADS=1

import argparse
import sys

from experiments.methods import METHODS
from experiments.run import RunSpec
from rag import make_retriever
from routing.ga_router import GARouter
from weights.llm_policy import LLMWeights


def _llm(use_rag: bool, use_reflection: bool):
    return lambda cfg, seed: (GARouter(cfg, seed=seed), LLMWeights(
        cfg, use_rag=use_rag, use_reflection=use_reflection, retriever=make_retriever(cfg) if use_rag else None))


METHODS["GA-LLM-noReflection"] = _llm(True, False)
METHODS["GA-LLM-noRAG"] = _llm(False, True)
VARIANTS = ["GA-LLM-RAG", "GA-LLM-noReflection", "GA-LLM-noRAG", "GA-LLM-RAG@FIFO", "GA-W:default"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    over = {"sim": {"duration_s": 300}, "ga": {"time_limit_s": None}, "experiment": {"weight_grid": {"default": None}}}
    specs = [RunSpec(m, 4.0, s, "pub_ablation", "pub_ablation", over) for m in VARIANTS for s in (1, 2, 3)]
    return 1 if run_specs(specs, a.workers) else 0


if __name__ == "__main__":
    sys.exit(main())
