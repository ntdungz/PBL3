"""weights/llm_policy.py với FakeClient + tích hợp mô phỏng thật."""
from __future__ import annotations

import itertools
import json

import pytest

from core.types import SERVICE_TYPES, WEIGHT_KEYS
from llm.client import FakeClient, LLMError, LLMRefusal
from llm.demo import SAMPLE_HISTORY, SAMPLE_REQUESTS, SAMPLE_RETRIEVED, SAMPLE_STATE
from sim.config import load_config
from weights.fixed import FixedWeights
from weights.llm_policy import LLMWeights, Retriever, is_anomalous

W = {"delay_sensitive": {"delay": 0.5, "congestion": 0.4, "energy": 0.1},
     "bandwidth_sensitive": {"delay": 0.1, "congestion": 0.8, "energy": 0.1},
     "best_effort": {"delay": 0.2, "congestion": 0.3, "energy": 0.5}}
QP = {"delay_sensitive": 0, "bandwidth_sensitive": 1, "best_effort": 2}
GOOD = json.dumps({"rationale": "ISL nóng: tăng congestion cho bandwidth.", "weights": W,
                   "queue_priority": QP})
INFO_KEYS = {"latency_ms", "fallback", "reasoning", "retrieved_ids", "cached", "input_tokens",
             "output_tokens", "errors", "called", "model"}


def _cfg(**llm) -> dict:
    return load_config(overrides={"queue": {"priority": {"n_classes": 3}}, "llm": llm})


class StubRetriever:
    def __init__(self) -> None:
        self.calls = []

    def retrieve(self, state: dict, k: int) -> list[dict]:
        self.calls.append(k)
        return SAMPLE_RETRIEVED[:k]


def _decide(pol):
    return pol.decide(SAMPLE_STATE, SAMPLE_REQUESTS, SAMPLE_HISTORY)


def test_good_output() -> None:
    c = FakeClient(GOOD, latency_ms=777.0)
    w, info = _decide(LLMWeights(_cfg(), c))
    assert INFO_KEYS <= set(info) and not info["fallback"] and info["called"]
    assert info["latency_ms"] == 777.0 and info["errors"] == [] and "ISL" in info["reasoning"]
    assert w["bandwidth_sensitive"]["congestion"] == pytest.approx(0.8)
    assert "queue_priority" not in info                      # control_priority tắt
    _, _, schema = c.calls[0]
    assert "queue_priority" not in schema["properties"]


def test_control_priority_on() -> None:
    c = FakeClient(GOOD)
    w, info = _decide(LLMWeights(_cfg(control_priority=True), c))
    assert info["queue_priority"] == QP and not info["fallback"]
    system, _, schema = c.calls[0]
    assert "## Queue priority classes" in system and "queue_priority" in schema["required"]


def test_control_priority_bad_priority_keeps_weights() -> None:
    bad = json.dumps({"rationale": "", "weights": W, "queue_priority": {**QP, "best_effort": 9}})
    w, info = _decide(LLMWeights(_cfg(control_priority=True), FakeClient(bad)))
    assert not info["fallback"] and "queue_priority" not in info and info["errors"]
    assert w["bandwidth_sensitive"]["congestion"] == pytest.approx(0.8)


@pytest.mark.parametrize("script", [
    "không có JSON",
    json.dumps({"weights": {"delay_sensitive": W["delay_sensitive"]}}),
    LLMError("timeout"),
    LLMRefusal("refusal"),
    RuntimeError("bất ngờ"),
])
def test_fallback(script) -> None:
    w, info = _decide(LLMWeights(_cfg(control_priority=True), FakeClient(script)))
    assert info["fallback"] and info["errors"] and "queue_priority" not in info
    assert w == FixedWeights(_cfg()).decide({}, [], [])[0]
    assert INFO_KEYS <= set(info)


def test_refusal_from_stop_reason_falls_back() -> None:
    w, info = _decide(LLMWeights(_cfg(), FakeClient(GOOD, stop_reason="refusal")))
    assert info["fallback"] and "LLMRefusal" in info["errors"][0]


def test_rag_requires_retriever_and_uses_it() -> None:
    with pytest.raises(ValueError):
        LLMWeights(_cfg(), FakeClient(GOOD), use_rag=True)
    r = StubRetriever()
    assert isinstance(r, Retriever)
    c = FakeClient(GOOD)
    _, info = _decide(LLMWeights(_cfg(), c, use_rag=True, retriever=r))
    assert info["retrieved_ids"] == ["kb-0017"] and r.calls == [3]
    assert "kb-0017" in c.calls[0][1]


def test_retriever_error_falls_back() -> None:
    class Broken:
        def retrieve(self, state, k):
            raise OSError("faiss hỏng")

    c = FakeClient(GOOD)
    _, info = _decide(LLMWeights(_cfg(), c, use_rag=True, retriever=Broken()))
    assert info["fallback"] and not c.calls


def test_flags_change_prompt() -> None:
    c = FakeClient(GOOD)
    _decide(LLMWeights(_cfg(), c, use_intent=True, use_reflection=True))
    system, user, _ = c.calls[0]
    assert "## Sample requests" in user and "## Recent epochs" in user
    assert "## Operator requests" in system


def test_cache_hit_reports_cached(tmp_path) -> None:
    cfg = _cfg(cache_dir=str(tmp_path / "cache"), log_dir=str(tmp_path / "logs"))
    c = FakeClient(GOOD, cfg, latency_ms=900.0, cache=True)
    pol = LLMWeights(cfg, c)
    _decide(pol)
    w, info = _decide(pol)
    assert info["cached"] and info["latency_ms"] == 900.0 and c.n_calls == 1


def test_on_anomaly_mode() -> None:
    cfg = _cfg(call_mode="on_anomaly", control_priority=True)
    calm = {**SAMPLE_STATE, "n_congested_links": 0, "n_failed_nodes": 0, "recent_loss_rate": 0.0}
    assert is_anomalous(SAMPLE_STATE, cfg) and not is_anomalous(calm, cfg)
    c = FakeClient(GOOD)
    pol = LLMWeights(cfg, c)
    w1, i1 = pol.decide(calm, [], [])                # lần đầu luôn gọi
    w2, i2 = pol.decide(calm, [], [])                # yên ⇒ giữ
    assert len(c.calls) == 1 and i1["called"] and not i2["called"]
    assert w2 == w1 and i2["queue_priority"] == QP and not i2["fallback"]
    pol.decide(SAMPLE_STATE, [], [])                 # bất thường ⇒ gọi
    assert len(c.calls) == 2
    with pytest.raises(ValueError):
        LLMWeights(_cfg(call_mode="sometimes"), c)


# ---------------------------------------------------------------- tích hợp mô phỏng thật
@pytest.fixture(scope="module")
def sim_setup():
    from sim.traffic import generate_flows
    from topology import load_topology
    cfg = load_config(overrides={"sim": {"duration_s": 120, "decision_epoch_s": 60},
                                 "traffic": {"load_scale": 0.3},
                                 "ga": {"population": 10, "generations": 5},
                                 "queue": {"priority": {"n_classes": 3}}})
    topo = load_topology(cfg)
    return cfg, topo, generate_flows(cfg, topo.gs_names, 1)


@pytest.mark.parametrize("rag,intent,refl,prio", list(itertools.product([False, True], repeat=4)))
def test_simulation_all_flag_combos(sim_setup, rag, intent, refl, prio) -> None:
    from routing.ga_router import GARouter
    from sim.engine import run_simulation
    base, topo, flows = sim_setup
    cfg = {**base, "llm": {**base["llm"], "control_priority": prio}}
    c = FakeClient(GOOD)
    pol = LLMWeights(cfg, c, use_rag=rag, use_intent=intent, use_reflection=refl,
                     retriever=StubRetriever() if rag else None)
    res = run_simulation(cfg, GARouter(cfg, seed=1), pol, topo=topo, flows=flows, seed=1)
    assert len(res.decide_calls) == 2 and len(res.history) == 2
    for call, rec in zip(res.decide_calls, res.history):
        info = call["info"]
        assert INFO_KEYS <= set(info) and not info["fallback"]
        assert ("queue_priority" in info) == prio
        assert info["retrieved_ids"] == (["kb-0017"] if rag else [])
        assert rec["info"] is info
        for s in SERVICE_TYPES:
            assert abs(sum(rec["weights"][s][k] for k in WEIGHT_KEYS) - 1) < 1e-9
    # chu kỳ 2: reflection thấy lịch sử chu kỳ 1
    assert ("## Recent epochs" in c.calls[1][1]) == refl
    assert "## Recent epochs" not in c.calls[0][1]
