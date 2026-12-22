# CORE-LEO: Two-Level LLM + RAG + Genetic Algorithm Routing for LEO Satellite Networks

A simulation and evaluation framework for **Quality-of-Service (QoS) routing in LEO satellite constellations** (Telesat 351-satellite Walker constellation with eclipse-induced battery shutdowns and hotspot congestion).

The system implements a **two-level control architecture**:
- **Upper Level (Slow Control Plane, per epoch $\Delta T = 60\text{ s}$):** An LLM policy agent (`GA-LLM-RAG`) augmented with **RAG** (`FAISS` / `Qdrant` over a 48-case multi-scenario knowledge base) and **Reflection** (last 3 epochs KPI history) tunes per-service objective weights $(w_d, w_c, w_e)$ and queue priority classes under simplex guardrails.
- **Lower Level (Fast Optimization Plane, per slot $\Delta t = 1\text{ s}$ / epoch):** A **Genetic Algorithm (`GARouter`)** selects optimal paths for all active flows from $K=5$ penalty-Dijkstra candidates, minimizing delay, queue congestion, and energy cost over a discrete-time LEO simulator with eclipse shadow physics and multi-class priority queues.

---

## 1. System Architecture

![CORE-LEO Architecture](docs/figures/architecture.png)

### How Each Component Works
1. **State Telemetry & 12-D StateVectorizer (`rag/vectorizer.py`):** Encodes network state (`queue_mean`, `queue_p90`, `n_hot_sats`, `n_congested_links`, `n_low_battery_sats`, `n_failed_nodes`, `load_ratio`, recent loss/delay, and the 3-service mix) into a z-scored, L2-normalized 12-dimensional feature vector.
2. **RAG Knowledge Base (`rag/__init__.py`, `rag/qdrant_store.py`, `data/kb/core_leo_kb.jsonl`):** Stores 48 historical optimal `(state → best_weights)` cases across 4 stress scenarios (`eclipse_east`, `eclipse_west`, `eclipse_failure`, `eclipse_low_bat`) and retrieves the Top-$K$ nearest cases via cosine similarity (`FAISS IndexFlatIP` or `Qdrant`).
3. **LLM Policy + Reflection (`weights/llm_policy.py`, `llm/client.py`):** Calls an OpenAI-compatible LLM (`cx/gpt-6-luna(high)`) with the current telemetry, Top-$K$ retrieved cases, and 3-epoch reflection history to reason about service weights and queue priority mapping.
4. **Guardrails (`llm/guardrails.py`):** Projects weights onto the bounded simplex $[0.05, 0.90]$ ($\sum w = 1.0$ per service) and falls back to `FixedWeights` if any schema or network error occurs.
5. **GA Scheduler (`routing/ga_router.py`, `ga/scheduler.py`):** Evaluates candidate paths against $J = \sum (w_d D + w_c C + w_e E) + \text{penalties}$ with tournament selection, uniform crossover and elitism (1-opt local search is available but off by default).

---

## 2. Evaluated Methods

Only four routing methods are evaluated in this repository:

| Method | Level 1 (Weight / Priority Policy) | Level 2 (Path Routing) |
| :--- | :--- | :--- |
| **`Min-delay`** | None | Shortest-path Dijkstra (propagation delay) |
| **`DQ-Dijkstra`** | None | Delay + Queue-aware Dijkstra |
| **`GA-KNN`** | $k$-NN weighted interpolation over RAG KB | Genetic Algorithm ($K=5$ candidates) |
| **`GA-LLM-RAG`** | LLM + RAG (`FAISS`/`Qdrant`) + 3-epoch Reflection | Genetic Algorithm ($K=5$ candidates) |

---

## 3. Experimental Results (`core_leo_telesat`)

Scenario: **Telesat 351 satellites** (`27 planes × 13 sats`, `isl_rate_mbps: 40`, `load_scale: 3`, `duration: 300 s`, `decision_epoch: 60 s`, eclipse shadow + battery hysteresis `0.15 / 0.25`, regional hotspots).

| Method | Packet Loss Rate ↓ | Queue Loss Rate ↓ | QoS Violation Rate ↓ | Avg Delay (ms) ↓ | Throughput (Mbps) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Min-delay`** | 9.29% | 9.29% | 11.84% | 58.33 | 1282.26 |
| **`DQ-Dijkstra`** | 5.44% | 5.44% | 9.80% | 62.05 | 1336.75 |
| **`GA-KNN`** | 1.86% | 1.86% | 4.02% | 49.26 | 1387.27 |
| **`GA-LLM-RAG`** | **1.78%** | **1.78%** | **3.14%** | **47.83** | **1388.49** |

**Key Takeaways:**
- **`GA-LLM-RAG` vs `Min-delay`:** Reduces packet loss by **80.9%** (`9.29% → 1.78%`), cuts QoS violations by **73.5%** (`11.84% → 3.14%`), and lowers average delay by **18.0%** (`58.33 ms → 47.83 ms`).
- **`GA-LLM-RAG` vs `DQ-Dijkstra`:** Reduces packet loss by **67.3%** (`5.44% → 1.78%`), cuts QoS violations by **68.0%** (`9.80% → 3.14%`), and lowers average delay by **22.9%** (`62.05 ms → 47.83 ms`).
- **`GA-LLM-RAG` vs `GA-KNN`:** LLM reasoning + Reflection further reduces QoS violations by **21.9%** (`4.02% → 3.14%`) and improves delay (`49.26 ms → 47.83 ms`).

### Visual Comparison

| Packet Loss Rate | QoS Violation Rate |
| :---: | :---: |
| ![Loss Rate](docs/figures/core_leo_telesat/loss_rate.png) | ![QoS Violation Rate](docs/figures/core_leo_telesat/qos_violation_rate.png) |

| Average Delay (ms) | Throughput (Mbps) |
| :---: | :---: |
| ![Delay](docs/figures/core_leo_telesat/delay_ms.png) | ![Throughput](docs/figures/core_leo_telesat/throughput_mbps.png) |

---

## 4. Repository Structure

```text
PBL3/
├── analysis/
│   ├── draw_arch.py            # Generates docs/figures/architecture.png
│   └── plots.py                # Aggregates runs and generates evaluation plots
├── configs/
│   ├── default.yaml            # Default simulation, GA, LLM, and RAG config
│   └── experiments/
│       ├── core_leo.yaml               # Base CORE-LEO eclipse scenario
│       ├── core_leo_noshut.yaml        # Control: CORE-LEO without battery shutdown
│       ├── core_leo_cmp.yaml           # Sweep: battery shutdown on vs off
│       ├── core_leo_sens.yaml          # Sweep: GA weight-grid sensitivity on core_leo
│       ├── core_leo_telesat.yaml       # Telesat 351-sat eclipse + LLM config
│       ├── core_leo_telesat_eval.yaml  # 4-method evaluation sweep plan
│       ├── core_leo_telesat_nolimit.yaml # 5-method × 3 loads × 3 seeds, no GA time limit
│       ├── core_leo_starlink.yaml      # Starlink shell 1 (72×22) via Hypatia satgenpy
│       └── core_leo_starlink_eval.yaml # 5-method × 3 loads × 3 seeds on Starlink
├── core/                       # Data types, metrics, priority & critical flow utils
├── data/kb/                    # Prebuilt 48-entry multi-scenario RAG KB (.jsonl)
├── docs/figures/               # Architecture diagram & core_leo_telesat figures
├── experiments/
│   ├── build_kb.py             # Generates labeled KB entries across stress scenarios
│   ├── methods.py              # Registry: Min-delay, DQ-Dijkstra, GA-KNN, GA-LLM-RAG
│   ├── run.py                  # Single simulation runner
│   └── sweep.py                # Parallel experiment sweep runner
├── ga/                         # Genetic Algorithm scheduler & operators
├── llm/                        # OpenAI-compatible client, prompts, JSON guardrails
├── rag/                        # StateVectorizer, FAISS KBRetriever, QdrantStore
├── routing/                    # Dijkstra baselines, candidate generator, GARouter
├── sim/                        # LEO network simulator, priority queue, eclipse energy
├── tests/                      # Unit & integration test suite
├── topology/                   # Constellation loaders (Walker fallback & Hypatia)
└── weights/                    # WeightPolicy implementations (KNN, LLM, Fixed fallback)
```

---

## 5. Quickstart

### Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy networkx pyyaml pandas sgp4 skyfield anthropic python-dotenv faiss-cpu qdrant-client matplotlib pytest
```

Configure `.env` (for `GA-LLM-RAG` live API calls):
```env
OPENAI_BASE_URL=https://llm.tanlinh.dev/v1
OPENAI_API_KEY=<your-api-key>
OPENAI_MODEL=cx/gpt-6-luna(high)
```

### Build the RAG Knowledge Base (Optional — prebuilt in `data/kb/core_leo_kb.jsonl`)
```bash
.venv/bin/python -m experiments.build_kb --out data/kb/core_leo_kb.jsonl --seed 101
```

### Run the 4-Method Evaluation & Plot Results
```bash
.venv/bin/python -m experiments.sweep configs/experiments/core_leo_telesat_eval.yaml --workers 1
.venv/bin/python -m analysis.plots results/core_leo_telesat_eval --fig-dir docs/figures/core_leo_telesat
```

### Run Tests
```bash
.venv/bin/pytest -q tests/test_build_kb.py tests/test_exp_runner.py tests/test_ga_scheduler.py \
  tests/test_knn_policy.py tests/test_llm_client.py tests/test_llm_guardrails.py \
  tests/test_llm_prompts.py tests/test_methods_llm_rag.py tests/test_prio_queue.py \
  tests/test_qdrant_retriever.py tests/test_rag_retriever.py tests/test_routing_candidates.py \
  tests/test_routing_dijkstra.py tests/test_sim_eclipse_shutdown.py \
  tests/test_sim_queue_energy_failures.py tests/test_sim_traffic.py tests/test_weights_policies.py
```
