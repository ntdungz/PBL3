"""Test phân tích: bảng tổng hợp, hình, khoảng trống oracle (trên vài lần chạy ngắn thật)."""
from __future__ import annotations

import pandas as pd
import pytest

from analysis.plots import aggregate, load_runs, plot_timeline, plot_vs_load
from analysis.sensitivity import oracle_table, set_means, to_markdown
from experiments.methods import GRID_PREFIX
from experiments.run import RunSpec
from experiments.sweep import run_specs

SHORT = {"sim": {"duration_s": 180, "decision_epoch_s": 60},
         "experiment": {"weight_grid": {
             "default": None,
             "d90": {s: {"delay": 0.9, "congestion": 0.05, "energy": 0.05}
                     for s in ("delay_sensitive", "bandwidth_sensitive", "best_effort")}}}}


@pytest.fixture(scope="module")
def exp_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("res")
    specs = [RunSpec(m, 0.5, s, "failure", "mini", SHORT, str(root))
             for m in (GRID_PREFIX + "default", GRID_PREFIX + "d90", "DQ-Dijkstra") for s in (1, 2)]
    assert run_specs(specs, workers=3, verbose=False) == []
    return root / "mini"


def test_load_and_aggregate(exp_dir) -> None:
    df = load_runs(exp_dir)
    assert len(df) == 6 and set(df.method) == {GRID_PREFIX + "default", GRID_PREFIX + "d90", "DQ-Dijkstra"}
    assert {"loss_rate_queue", "delay_sensitive.qos_violation_rate", "route_mean_s"} <= set(df.columns)
    agg = aggregate(df)
    assert len(agg) == 3 and (agg["n"] == 2).all()
    assert {"loss_rate_mean", "loss_rate_std"} <= set(agg.columns)


def test_plots_written(exp_dir, tmp_path) -> None:
    df = load_runs(exp_dir)
    files = plot_vs_load(df, tmp_path)
    assert files and all(f.stat().st_size > 1000 for f in files)
    tl = plot_timeline(exp_dir, tmp_path, "failure", [0.5], [100.0])
    assert len(tl) == 1 and tl[0].exists()


def test_oracle_gap(exp_dir) -> None:
    df = load_runs(exp_dir)
    t = oracle_table(df)
    assert len(t) == 1
    r = t.iloc[0]
    assert r.n_sets == 2 and r.n_seeds == 2
    assert r.best_score <= r.default_score + 1e-12 and r.gap_abs >= 0
    assert 1 <= r.rank_default <= 2
    assert "| failure | 0.5 |" in to_markdown(t, "mini")
    assert isinstance(set_means(df), pd.DataFrame)


def test_markdown_tables(exp_dir) -> None:
    from analysis.plots import TABLE_METRICS, markdown_tables
    md = markdown_tables(aggregate(load_runs(exp_dir)), TABLE_METRICS)
    assert "| DQ-Dijkstra |" in md and "tải 0.5" in md and "±" in md


def test_priority_compare_paired() -> None:
    from analysis.priority import METRICS, compare, to_markdown
    cols = {c: 0.2 for c, _ in METRICS}
    base = pd.DataFrame([{"scenario": "base", "load": 3.0, "seed": s, **cols} for s in (1, 2, 3)])
    var = base.copy()
    var["crit_qos"] = [0.05, 0.06, 0.04]
    c = compare(base, var)
    assert len(c) == 1 and c.iloc[0].n == 3
    assert c.iloc[0].crit_qos_base == pytest.approx(20.0) and c.iloc[0].crit_qos_var == pytest.approx(5.0)
    assert c.iloc[0].crit_qos_t < -10
    assert "| 3 |" in to_markdown(c, "x")
