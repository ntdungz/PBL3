"""Test hàm phụ của probe và phân tích ablation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.ga_ablation import PROBE_METHODS, paired_vs_ref, ref_of, scenarios_of, snapshot_gap
from experiments.ablation_probe import _pearson, _rank, _spearman, correlation_rows, gens_to, per_flow_components
from ga.scheduler import FitnessEvaluator
from routing.candidates import CandidateGenerator
from tests.fake_net import build_fake_net, make_flows
from weights.base import default_weights


def test_gens_to() -> None:
    h = [10.0, 6.0, 5.5, 5.1, 5.0, 5.0]
    assert gens_to(h, 0.5) == 1           # cải thiện 4/5 ≥ 50%
    assert gens_to(h, 0.95) == 3          # 4,9/5 = 98%
    assert gens_to(h, 0.99) == 4
    assert gens_to([3.0, 3.0], 0.95) == 0
    assert gens_to(h, 0.95, final=4.0) is None   # chưa đạt mức của lần chạy dài hơn


def test_rank_and_correlations() -> None:
    x = np.array([3.0, 1.0, 2.0, 2.0, 5.0])
    assert np.allclose(_rank(x), pd.Series(x).rank().to_numpy() - 1)
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert _pearson(a, 2 * a + 1) == pytest.approx(1.0)
    assert _spearman(a, a ** 3) == pytest.approx(1.0)
    assert _spearman(a, -a) == pytest.approx(-1.0)
    assert np.isnan(_pearson(a, np.ones(4)))


def test_correlation_rows_on_fake_net() -> None:
    net = build_fake_net(gs_links=3)
    flows = make_flows(net, 15, seed=1)
    cands = CandidateGenerator(net.cfg, seed=1).for_flows(net, flows)
    ev = FitnessEvaluator(net, flows, cands, default_weights(net.cfg), net.cfg)
    ctx = np.zeros(len(flows), dtype=np.int64)
    comp = per_flow_components(ev, ctx)
    _, det = ev.evaluate(ctx[None, :], details=True)
    assert np.allclose(comp["D"][:, 0], det["D"][0]) and np.allclose(comp["E"][:, 0], det["E"][0])
    rows, pooled = correlation_rows(ev, comp)
    assert rows and set(pooled) == {f"{m}_{p}" for m in ("pear", "spear") for p in ("DC", "DE", "CE")}
    assert all(r["spread_E"] >= 0 for r in rows)


def test_snapshot_gap() -> None:
    row = {"scenario": "base", "load": 2.0, "seed": 1, "t": 60.0, "n_flows": 10}
    row |= {f"J_{m}": 100.0 for m in PROBE_METHODS}
    row |= {"J_Cand0": 200.0, "J_Greedy-K+LS": 90.0, "J_GA-Fixed": 120.0}
    g = snapshot_gap(pd.DataFrame([row]))
    assert g["gap_Cand0"][0] == pytest.approx(1.0) and g["gap_Greedy-K+LS"][0] == pytest.approx(0.0)
    assert g["gap_GA-Fixed"][0] == pytest.approx(30 / 110)
    assert bool(g["best_Greedy-K+LS"][0]) and not bool(g["best_GA-Fixed"][0])


def test_paired_vs_ref() -> None:
    assert ref_of("Greedy-K") == "GA-Fixed" and ref_of("Greedy-K+LS@Static-Prio") == "GA-Fixed@Static-Prio"
    rows = []
    for s in range(1, 4):
        rows += [{"scenario": "base", "method": "GA-Fixed", "load": 2.0, "seed": s, "score": 0.10 + 0.01 * s},
                 {"scenario": "base", "method": "Greedy-K", "load": 2.0, "seed": s, "score": 0.08 + 0.01 * s + 0.001 * s}]
    p = paired_vs_ref(pd.DataFrame(rows), ["score"]).set_index("method")
    assert p.loc["Greedy-K", "score_d"] == pytest.approx(-0.02 + 0.002)
    assert p.loc["GA-Fixed", "score_d"] == 0.0
    assert p.loc["Greedy-K", "score_t"] < 0


def test_scenarios_of_keeps_unknown_names() -> None:
    df = pd.DataFrame({"scenario": ["telesat_hotspot", "failure", "telesat", "base"]})
    assert scenarios_of(df) == ["base", "failure", "telesat", "telesat_hotspot"]
