"""Test hạ tầng thí nghiệm: registry phương pháp, run_one (JSON, bỏ qua/kiểm tra hash), sweep."""
from __future__ import annotations

import json

import pytest
import yaml

from experiments.methods import GRID_PREFIX, METHODS, ConstantWeights, expand_methods, is_ga, make_method
from experiments.run import RunSpec, build_config, config_hash, run_one
from experiments.sweep import load_plan, parse_set, run_specs
from tests.fake_net import load_cfg
from weights.base import default_weights, normalize_weights

SHORT = {"sim": {"duration_s": 180, "decision_epoch_s": 60}}   # cùng thời lượng với test engine (dùng lại cache topo)


def test_registry_has_core_methods() -> None:
    assert set(METHODS) == {"Min-delay", "DQ-Dijkstra", "GA-KNN", "GA-LLM-RAG"}
    cfg = load_cfg()
    for name in ("Min-delay", "DQ-Dijkstra", "GA-KNN"):
        router, policy = make_method(name, cfg, 1)
        assert hasattr(router, "route")
        assert (policy is None) == (not is_ga(name))


def test_grid_method_and_expand() -> None:
    w = {s: {"delay": 0.9, "congestion": 0.05, "energy": 0.05} for s in default_weights(load_cfg())}
    cfg = load_cfg() | {"experiment": {"weight_grid": {"default": None, "d90": w}}}
    _, pol = make_method(GRID_PREFIX + "d90", cfg, 1)
    got, info = pol.decide({}, [], [])
    assert got["best_effort"]["delay"] == pytest.approx(0.9) and info["fallback"] is False
    _, pol0 = make_method(GRID_PREFIX + "default", cfg, 1)
    got0, ref = pol0.decide({}, [], [])[0], normalize_weights(default_weights(cfg), cfg)
    assert all(got0[s] == pytest.approx(ref[s]) for s in ref)
    with pytest.raises(KeyError):
        make_method(GRID_PREFIX + "nope", cfg, 1)
    with pytest.raises(KeyError):
        make_method("Không-có", cfg, 1)
    assert expand_methods(["DQ-Dijkstra", GRID_PREFIX + "*"], cfg["experiment"]) == \
        ["DQ-Dijkstra", GRID_PREFIX + "default", GRID_PREFIX + "d90"]
    assert isinstance(pol, ConstantWeights)


def test_build_config_merge_order() -> None:
    spec = RunSpec("GA-KNN", 2.5, 7, "core_leo", "t", {"ga": {"population": 10}})
    cfg = build_config(spec)
    assert cfg["seed"] == 7 and cfg["traffic"]["load_scale"] == 2.5
    assert cfg["ga"]["population"] == 10 and cfg["energy"]["eclipse_enabled"]
    with pytest.raises(FileNotFoundError):
        build_config(RunSpec("GA-KNN", 1, 1, "không_có_kịch_bản"))


def test_parse_set() -> None:
    assert parse_set(["ga.penalty.queue_overflow=30", "x=abc", "y.z=[1, 2]"]) == \
        {"ga": {"penalty": {"queue_overflow": 30}}, "x": "abc", "y": {"z": [1, 2]}}


@pytest.mark.parametrize("method", ["DQ-Dijkstra", "GA-KNN"])
def test_run_one_writes_json_and_resumes(tmp_path, method) -> None:
    spec = RunSpec(method, 0.5, 3, "core_leo", "t", SHORT, str(tmp_path))
    d = run_one(spec)
    p = spec.out_path()
    assert p.exists() and p.parent.name == method
    j = json.loads(p.read_text())
    assert {"summary", "history", "slot_log", "config", "config_hash", "seed", "git", "ga"} <= set(j)
    assert j["config_hash"] == config_hash(build_config(spec)) == d["config_hash"]
    assert len(j["history"]) == 3 and len(j["slot_log"]["t"]) == 180
    assert set(j["history"][0]) == {"t", "state", "weights", "metrics", "info"}
    assert "loss_rate_queue" in j["summary"]["all"]
    if method.startswith("GA"):
        assert j["ga"]["n_calls"] > 0 and len(j["ga"]["epoch_calls"]) == 3
        assert "retrieved_ids" in j["history"][0]["info"]
    assert run_one(spec) is None                                   # đã có ⇒ bỏ qua
    stale = RunSpec(method, 0.5, 3, "core_leo", "t", SHORT | {"ga": {"population": 7}}, str(tmp_path))
    with pytest.raises(RuntimeError):                              # cùng đường dẫn, config khác
        run_one(stale)


def test_sweep_parallel_same_flows_across_methods(tmp_path) -> None:
    plan = {"name": "mini", "scenarios": ["core_leo"], "methods": ["Min-delay", "DQ-Dijkstra"],
            "loads": [0.5], "seeds": [1, 2], "overrides": SHORT, "results_dir": str(tmp_path)}
    f = tmp_path / "mini.yaml"
    f.write_text(yaml.safe_dump(plan))
    name, specs = load_plan(f)
    assert name == "mini" and len(specs) == 4
    assert run_specs(specs, workers=2, verbose=False) == []
    res = {(s.method, s.seed): json.loads(s.out_path().read_text())["summary"]["all"] for s in specs}
    for seed in (1, 2):                                            # cùng seed ⇒ cùng luồng ⇒ cùng tải đưa vào
        assert res[("Min-delay", seed)]["offered_mbps"] == pytest.approx(res[("DQ-Dijkstra", seed)]["offered_mbps"])
    assert res[("Min-delay", 1)]["offered_mbps"] != pytest.approx(res[("Min-delay", 2)]["offered_mbps"])
    assert run_specs(specs, workers=2, verbose=False) == []        # chạy lại: bỏ qua hết
