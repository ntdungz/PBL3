# Nâng cao chất lượng mạng truyền thông cho mạng vệ tinh kết hợp ứng dụng AI/LLM

**CORE-LEO: Two-Level LLM + RAG + Genetic Algorithm Routing for LEO Satellite Networks**

A simulation and evaluation framework for **Quality-of-Service (QoS) routing in LEO satellite constellations** (Telesat 351-satellite Walker constellation with eclipse-induced battery shutdowns and hotspot congestion).

The system implements a **two-level control architecture**:

- **Upper Level (Slow Control Plane, per epoch $\Delta T = 60\text{ s}$):** An LLM policy agent (`GA-LLM-RAG`) augmented with **RAG** (`FAISS` / `Qdrant` over a 48-case multi-scenario knowledge base) and **Reflection** (last 3 epochs KPI history) tunes per-service objective weights $(w_d, w_c, w_e)$ under simplex guardrails.
  - In the evaluated configs the LLM is called only when the state is anomalous (`llm.call_mode: on_anomaly`); otherwise the previous weights are kept.
  - Queue priority classes are a fixed per-service mapping; letting the LLM set them is implemented but off (`llm.control_priority: false`) and not evaluated.
- **Lower Level (Fast Optimization Plane, per slot $\Delta t = 1\text{ s}$ / epoch):** A **Genetic Algorithm (`GARouter`)** selects optimal paths for all active flows from $K=5$ penalty-Dijkstra candidates, minimizing delay, queue congestion, and energy cost over a discrete-time LEO simulator with eclipse shadow physics and multi-class priority queues.

## 1. System Architecture

![CORE-LEO Architecture](docs/figures/core_leo_architecture.png)

*Two-level control loop of CORE-LEO. In the simulator block, the thick line is a selected route between two ground stations (triangles), and the hollow circle is a satellite shut down on low battery.*

### How Each Component Works

1. **State Telemetry & 12-D StateVectorizer (`rag/vectorizer.py`):** Encodes network state (`queue_mean`, `queue_p90`, `n_hot_sats`, `n_congested_links`, `n_low_battery_sats`, `n_failed_nodes`, `load_ratio`, recent loss/delay, and the 3-service mix) into a z-scored, L2-normalized 12-dimensional feature vector.
2. **RAG Knowledge Base (`rag/__init__.py`, `rag/qdrant_store.py`, `data/kb/core_leo_kb.jsonl`):** Stores 48 historical optimal `(state → best_weights)` cases across 4 stress scenarios (`eclipse_east`, `eclipse_west`, `eclipse_failure`, `eclipse_low_bat`) and retrieves the Top-K nearest cases via cosine similarity (`FAISS IndexFlatIP` or `Qdrant`).
3. **LLM Policy + Reflection (`weights/llm_policy.py`, `llm/client.py`):** Calls an OpenAI-compatible LLM (`cx/gpt-6-luna(high)`) with the current telemetry, Top-K retrieved cases, and 3-epoch reflection history to reason about service weights.
4. **Guardrails (`llm/guardrails.py`):** Projects weights onto the bounded simplex $[0.05, 0.90]$ ($\sum w = 1.0$ per service) and falls back to `FixedWeights` if any schema or network error occurs.
5. **GA Scheduler (`routing/ga_router.py`, `ga/scheduler.py`):** Evaluates candidate paths against $J = \sum (w_d D + w_c C + w_e E) + \text{penalties}$ with tournament selection, uniform crossover and elitism (1-opt local search is available but off by default).

## 2. Evaluated Methods

The proposed `GA-LLM-RAG` is compared against two Dijkstra baselines and two GA controls that use the same lower level without an LLM, so the effect of the GA and the effect of the LLM can be read separately:

| Method | Level 1 (Weight / Priority Policy) | Level 2 (Path Routing) |
| :--- | :--- | :--- |
| `Min-delay` | None | Shortest-path Dijkstra (propagation delay) |
| `DQ-Dijkstra` | None | Delay + Queue-aware Dijkstra |
| `GA-W:default` | Fixed default weights (control) | Genetic Algorithm ($K=5$ candidates) |
| `GA-KNN` | $k$-NN weighted interpolation over RAG KB | Genetic Algorithm ($K=5$ candidates) |
| `GA-LLM-RAG` (proposed) | LLM + RAG (`FAISS`/`Qdrant`) + 3-epoch Reflection | Genetic Algorithm ($K=5$ candidates) |

## 3. Experimental Results

Each method is run at `load_scale` ∈ {2, 3, 4} with seeds {1, 2, 3} (`duration: 300 s`, `decision_epoch: 60 s`, eclipse shadow + battery hysteresis `0.15 / 0.25`, regional hotspots). The GA time limit is disabled (`ga.time_limit_s: null`) so every GA method runs the full number of generations and results do not depend on CPU load. Tables report `load_scale: 3`, mean ± std over 3 seeds.

### Telesat 351 satellites (`core_leo_telesat_nolimit`)

`27 planes × 13 sats`, `isl_rate_mbps: 40`.

| Method | Packet Loss Rate ↓ | QoS Violation Rate ↓ | Avg Delay (ms) ↓ | Throughput (Mbps) ↑ | LLM decide (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Min-delay` | 9.57 ± 0.26% | 11.47 ± 0.43% | 57.83 | 1244.2 | – |
| `DQ-Dijkstra` | 4.81 ± 0.75% | 9.60 ± 0.17% | 60.66 | 1309.4 | – |
| `GA-W:default` | 1.06 ± 0.17% | 2.55 ± 0.51% | 45.48 | 1361.1 | – |
| `GA-KNN` | 0.97 ± 0.15% | **2.21 ± 0.28%** | 45.55 | 1362.4 | – |
| `GA-LLM-RAG` | **0.79 ± 0.06%** | 2.47 ± 0.46% | **45.43** | **1364.9** | 2.29 |

### Starlink shell 1, 1584 satellites (`core_leo_starlink_eval`)

`72 planes × 22 sats`, 550 km, 53°, topology generated with Hypatia `satgenpy` (TLE + SGP4), same traffic/energy settings as Telesat.

| Method | Packet Loss Rate ↓ | QoS Violation Rate ↓ | Avg Delay (ms) ↓ | Throughput (Mbps) ↑ | LLM decide (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Min-delay` | 7.52 ± 0.51% | 11.43 ± 0.10% | 66.33 | 1272.2 | – |
| `DQ-Dijkstra` | 4.16 ± 0.38% | 9.87 ± 0.74% | 67.56 | 1318.6 | – |
| `GA-W:default` | 0.80 ± 0.03% | 3.36 ± 0.38% | 49.96 | **1364.7** | – |
| `GA-KNN` | 0.98 ± 0.11% | 3.68 ± 0.16% | 49.81 | 1362.2 | – |
| `GA-LLM-RAG` | **0.80 ± 0.14%** | **3.21 ± 0.06%** | **49.77** | **1364.7** | 4.25 |

`LLM decide (s)` is averaged over all decision epochs, including those where the LLM was not called, so the latency of an actual call is at least this high.

### QoS violation rate across loads (%, mean of 3 seeds)

| Constellation | Load | `Min-delay` | `DQ-Dijkstra` | `GA-W:default` | `GA-KNN` | `GA-LLM-RAG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Telesat | ×2 | 8.05 | 5.93 | **0.63** | 0.71 | 0.76 |
| Telesat | ×3 | 11.47 | 9.60 | 2.55 | **2.21** | 2.47 |
| Telesat | ×4 | 14.60 | 12.93 | 7.10 | **6.46** | 7.30 |
| Starlink | ×2 | 7.95 | 6.23 | 1.95 | 1.82 | **1.79** |
| Starlink | ×3 | 11.43 | 9.87 | 3.36 | 3.68 | **3.21** |
| Starlink | ×4 | 14.76 | 12.70 | **5.97** | 6.75 | 6.12 |

### Key Takeaways

- **Most of the gain comes from the GA, not the LLM.** GA (joint load-aware path assignment) vs `Min-delay`: about **−89%** packet loss on both constellations, **−78% / −71%** QoS violations (Telesat / Starlink) and **−21% / −25%** average delay. Loads ×2 and ×4 show the same trend.
- **Weight policy (`GA-W:default` vs `GA-KNN` vs `GA-LLM-RAG`):** averaged over 9 (load, seed) pairs, all differences are below 0.4 percentage points; at a single load the largest gap is 0.84 points (Telesat ×4, QoS, in favour of `GA-KNN`). With 3 seeds these results do not show a consistent benefit of the LLM over fixed weights. Penalty terms make up 66–88% of the GA objective at loads ×3–×4, so the weights mostly break ties between near-equivalent paths.
- **LLM vs KNN:** on Telesat `GA-KNN` has the lowest QoS violation (LLM better in 2/9 pairs); on Starlink `GA-KNN` falls below the default weights while `GA-LLM-RAG` beats KNN in 7/9 pairs (QoS) and 8/9 pairs (loss). The KB was built on the 66-satellite `core_leo` constellation; the LLM can discard retrieved cases that do not fit, KNN cannot.
- **LLM robustness:** 0/90 decision epochs fell back to fixed weights. This count includes epochs where the LLM was not called.

### Visual Comparison (Telesat, mean ± std vs load)

| Packet Loss Rate | QoS Violation Rate |
| :---: | :---: |
| ![Loss Rate](docs/figures/core_leo_telesat/loss_rate.png) | ![QoS Violation Rate](docs/figures/core_leo_telesat/qos_violation_rate.png) |

| Average Delay (ms) | Throughput (Mbps) |
| :---: | :---: |
| ![Delay](docs/figures/core_leo_telesat/delay_ms.png) | ![Throughput](docs/figures/core_leo_telesat/throughput_mbps.png) |

Starlink figures (same layout) are in [`docs/figures/core_leo_starlink/`](docs/figures/core_leo_starlink/).

## 4. Repository Structure

```text
PBL3/
├── analysis/
│   ├── draw_arch.py                       # Generates docs/figures/core_leo_architecture.png
│   └── plots.py                           # Aggregates runs and generates evaluation plots
├── configs/
│   ├── default.yaml                       # Default simulation, GA, LLM, and RAG config
│   └── experiments/
│       ├── core_leo.yaml                  # Base CORE-LEO eclipse scenario
│       ├── core_leo_noshut.yaml           # Control: CORE-LEO without battery shutdown
│       ├── core_leo_cmp.yaml              # Sweep: battery shutdown on vs off
│       ├── core_leo_sens.yaml             # Sweep: GA weight-grid sensitivity on core_leo
│       ├── core_leo_telesat.yaml          # Telesat 351-sat eclipse + LLM config
│       ├── core_leo_telesat_eval.yaml     # 4-method evaluation sweep plan
│       ├── core_leo_telesat_nolimit.yaml  # 5-method × 3 loads × 3 seeds, no GA time limit
│       ├── core_leo_starlink.yaml         # Starlink shell 1 (72×22) via Hypatia satgenpy
│       └── core_leo_starlink_eval.yaml    # 5-method × 3 loads × 3 seeds on Starlink
├── core/                                  # Data types, metrics, priority & critical flow utils
├── data/kb/                               # Prebuilt 48-entry multi-scenario RAG KB (.jsonl)
├── docs/figures/                          # Architecture diagram, core_leo_telesat & core_leo_starlink figures
├── experiments/
│   ├── build_kb.py                        # Generates labeled KB entries across stress scenarios
│   ├── methods.py                         # Registry: Min-delay, DQ-Dijkstra, GA-W:<name>, GA-KNN, GA-LLM-RAG
│   ├── run.py                             # Single simulation runner
│   └── sweep.py                           # Parallel experiment sweep runner
├── ga/                                    # Genetic Algorithm scheduler & operators
├── llm/                                   # OpenAI-compatible client, prompts, JSON guardrails
├── rag/                                   # StateVectorizer, FAISS KBRetriever, QdrantStore
├── routing/                               # Dijkstra baselines, candidate generator, GARouter
├── sim/                                   # LEO network simulator, priority queue, eclipse energy
├── tests/                                 # Unit & integration test suite
├── topology/                              # Constellation loaders (Walker fallback & Hypatia)
└── weights/                               # WeightPolicy implementations (KNN, LLM, Fixed fallback)
```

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

### Build the RAG Knowledge Base (Optional)

Prebuilt in `data/kb/core_leo_kb.jsonl`. To rebuild it:

```bash
.venv/bin/python -m experiments.build_kb --loads 1 2 3 --seeds 101 --duration 240 --out data/kb/core_leo_kb.jsonl
```

> [!WARNING]
> This overwrites the prebuilt file. It produces the same 48-case layout, but not an identical file: in a rerun, 33/48 cases matched exactly and 9/48 got different `best_weights`. Keep the prebuilt file to use the KB behind the results above.
>
> The retriever loads every `.json`/`.jsonl` file in `data/kb/`, so write experimental KBs to another folder.

### Run the Evaluation & Plot Results

```bash
# Telesat: 5 methods × 3 loads × 3 seeds (results in Section 3)
.venv/bin/python -m experiments.sweep configs/experiments/core_leo_telesat_nolimit.yaml --workers 8
.venv/bin/python -m analysis.plots results/core_leo_telesat_nolimit

# Starlink shell 1 (needs a Hypatia checkout; set constellation.satgenpy_path)
.venv/bin/python -m experiments.sweep configs/experiments/core_leo_starlink_eval.yaml --workers 8
.venv/bin/python -m analysis.plots results/core_leo_starlink_eval
```

`analysis.plots` writes `runs.csv`, `summary.csv`, `tables.md` and `plots/*.png` into the given results folder. Copy `plots/*.png` to `docs/figures/<scenario>/` to update the README figures. Existing result files are skipped, so an interrupted sweep can be resumed by re-running the same command.

### Run Tests

```bash
.venv/bin/pytest -q tests/test_build_kb.py tests/test_exp_runner.py tests/test_ga_scheduler.py \
  tests/test_knn_policy.py tests/test_llm_client.py tests/test_llm_guardrails.py \
  tests/test_llm_prompts.py tests/test_methods_llm_rag.py tests/test_prio_queue.py \
  tests/test_qdrant_retriever.py tests/test_rag_retriever.py tests/test_routing_candidates.py \
  tests/test_routing_dijkstra.py tests/test_sim_eclipse_shutdown.py \
  tests/test_sim_queue_energy_failures.py tests/test_sim_traffic.py tests/test_weights_policies.py
```
