# Nâng cao chất lượng mạng truyền thông cho mạng vệ tinh kết hợp ứng dụng AI/LLM

**CORE-LEO: Two-Level LLM + RAG + Genetic Algorithm Routing for LEO Satellite Networks**

A simulation and evaluation framework for **Quality-of-Service (QoS) routing in LEO satellite constellations** (Telesat 351 satellites and Starlink shell 1 with 1584 satellites, published link rates, hotspot congestion).

The system implements a **two-level control architecture**:

- **Upper Level (Slow Control Plane, per epoch $\Delta T = 60\text{ s}$):** An LLM policy agent (`GA-LLM-RAG`) augmented with **RAG** (`FAISS` / `Qdrant` over a 374-case knowledge base) and **Reflection** (last 3 epochs KPI history) tunes per-service objective weights $(w_d, w_c)$ under simplex guardrails.
  - In the evaluated configs the LLM is called only when the state is anomalous (`llm.call_mode: on_anomaly`); otherwise the previous weights are kept.
  - Queue priority classes are a fixed per-service mapping; letting the LLM set them is implemented but off (`llm.control_priority: false`) and not evaluated.
- **Lower Level (Fast Optimization Plane, per slot $\Delta t = 1\text{ s}$ / epoch):** A **Genetic Algorithm (`GARouter`)** selects optimal paths for all active flows from $K=5$ penalty-Dijkstra candidates, minimizing delay and congestion over a discrete-time LEO simulator with multi-class priority queues.

## 1. System Architecture

![CORE-LEO Architecture](docs/figures/core_leo_architecture.png)

*Two-level control loop of CORE-LEO. In the simulator block, the thick line is a selected route between two ground stations (triangles), and the hollow circle is a failed satellite.*

### How Each Component Works

1. **State Telemetry & 11-D StateVectorizer (`rag/vectorizer.py`):** Encodes network state (`queue_mean`, `queue_p90`, `n_hot_sats`, `n_congested_links`, `n_failed_nodes`, `load_ratio`, recent loss/delay, and the 3-service mix) into a z-scored, L2-normalized 11-dimensional feature vector.
2. **RAG Knowledge Base (`rag/__init__.py`, `rag/qdrant_store.py`, `data/kb_pub/core_leo_kb.jsonl`):** Stores 374 historical `(state → best_weights)` cases (200 from a 66-satellite constellation, 174 from Telesat; 5 scenarios × 4 loads × 2 seeds, epochs where all candidate weights tie are dropped) and retrieves the Top-K nearest cases via cosine similarity (`FAISS IndexFlatIP` or `Qdrant`).
3. **LLM Policy + Reflection (`weights/llm_policy.py`, `llm/client.py`):** Calls an OpenAI-compatible LLM (`claude-sonnet-5-5` in the results below) with the current telemetry, Top-K retrieved cases, and 3-epoch reflection history to reason about service weights.
4. **Guardrails (`llm/guardrails.py`):** Projects weights onto the bounded simplex $[0.10, 0.90]$ ($\sum w = 1.0$ per service) and falls back to `FixedWeights` if any schema or network error occurs.
5. **GA Scheduler (`routing/ga_router.py`, `ga/scheduler.py`):** Evaluates candidate paths against $J = \sum (w_d D + w_c C) + \text{penalties}$ with tournament selection, uniform crossover and elitism (1-opt local search is available but off by default).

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

Published link rates (Telesat ISL 10 / GSL 50 Gbps, Starlink ISL 200 / GSL 20 Gbps), 1000-packet queues, flows of 0.5 / 5 / 1.25 Gbps, regional hotspots, seeds {1, 2, 3} (`duration: 300 s`, `decision_epoch: 60 s`). Telesat is run at `load_scale` ∈ {2, 3, 4} and Starlink at {2, 3, 4, 12}. The GA time limit is disabled (`ga.time_limit_s: null`) so every GA method runs the full number of generations and results do not depend on CPU load. The tables report the load where each network becomes congested, mean ± std over 3 seeds.

### Telesat 351 satellites (`pub_telesat`, load ×3)

| Method | Packet Loss Rate ↓ | QoS Violation Rate ↓ | Avg Delay (ms) ↓ | Throughput (Gbps) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `Min-delay` | 9.41 ± 0.31% | 10.92 ± 0.35% | **37.25** | 311.6 |
| `DQ-Dijkstra` | 5.78 ± 0.11% | 10.27 ± 0.47% | 37.99 | 324.0 |
| `GA-W:default` | 1.01 ± 0.23% | **2.80 ± 0.14%** | 40.11 | 340.4 |
| `GA-KNN` | 1.01 ± 0.21% | 3.14 ± 0.45% | 40.10 | 340.5 |
| `GA-LLM-RAG` | **0.97 ± 0.25%** | 3.19 ± 0.53% | 40.10 | **340.6** |

### Starlink shell 1, 1584 satellites (`pub_starlink`, load ×12)

`72 planes × 22 sats`, 550 km, 53°, topology generated with Hypatia `satgenpy` (TLE + SGP4), same traffic settings as Telesat.

| Method | Packet Loss Rate ↓ | QoS Violation Rate ↓ | Avg Delay (ms) ↓ | Throughput (Gbps) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `Min-delay` | 0.87 ± 0.02% | 2.39 ± 0.21% | 42.78 | 1409.9 |
| `DQ-Dijkstra` | 0.74 ± 0.06% | 2.23 ± 0.26% | **42.77** | 1411.7 |
| `GA-W:default` | 0.08 ± 0.01% | 0.96 ± 0.13% | 43.58 | 1421.2 |
| `GA-KNN` | **0.06 ± 0.01%** | **0.91 ± 0.22%** | 43.59 | 1421.4 |
| `GA-LLM-RAG` | **0.06 ± 0.02%** | **0.91 ± 0.11%** | 43.54 | **1421.5** |

### QoS violation rate across loads (%, mean of 3 seeds)

| Constellation | Load | `Min-delay` | `DQ-Dijkstra` | `GA-W:default` | `GA-KNN` | `GA-LLM-RAG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Telesat | ×2 | 7.94 | 6.64 | 1.24 | **0.70** | 0.92 |
| Telesat | ×3 | 10.92 | 10.27 | **2.80** | 3.14 | 3.19 |
| Telesat | ×4 | 13.86 | 12.91 | **5.50** | 5.75 | 5.62 |
| Starlink | ×2 | 0.90 | 0.90 | 0.90 | 0.92 | 0.90 |
| Starlink | ×3 | 0.78 | 0.78 | 0.78 | 0.78 | 0.78 |
| Starlink | ×4 | 0.92 | 0.92 | 0.92 | 0.92 | 0.92 |
| Starlink | ×12 | 2.39 | 2.23 | 0.96 | **0.91** | **0.91** |

### Key Takeaways

- **Most of the gain comes from the GA, not the LLM.** GA with fixed weights vs `Min-delay` when the network is congested (Telesat ×3 / Starlink ×12): **−89% / −91%** packet loss and **−74% / −60%** QoS violations, at the cost of 0.8–2.9 ms more average delay.
- **Weight policy (`GA-W:default` vs `GA-KNN` vs `GA-LLM-RAG`):** averaged over the 9 Telesat (load, seed) pairs, the differences between `GA-LLM-RAG` and the other two are below 0.1 percentage points in both loss and QoS violations. With 3 seeds these results do not show a consistent benefit of the LLM over fixed weights. Penalty terms make up 53–76% of the GA objective on Telesat at loads ×3–×4, so the weights mostly break ties between near-equivalent paths.
- **Starlink at loads ×2–×4 is not congested**, so all methods give the same loss and nearly the same QoS violation rate. The remaining violations are delay-sensitive flows over the 100 ms limit, which `Min-delay` also violates.
- **LLM robustness:** the LLM was called in 54 of 105 decision epochs and never fell back to fixed weights; a call takes 2.6 s (median) and 10.1 s at most.

### Visual Comparison (both constellations, mean ± std vs load)

| Packet Loss Rate | QoS Violation Rate |
| :---: | :---: |
| ![Loss Rate](docs/figures/pub_eval/loss_rate.png) | ![QoS Violation Rate](docs/figures/pub_eval/qos_violation_rate.png) |

| Average Delay (ms) | Throughput (Mbps) |
| :---: | :---: |
| ![Delay](docs/figures/pub_eval/delay_ms.png) | ![Throughput](docs/figures/pub_eval/throughput_mbps.png) |

## 4. Repository Structure

```text
PBL3/
├── analysis/
│   ├── draw_arch.py                       # Generates docs/figures/core_leo_architecture.png
│   ├── plots.py                           # Aggregates runs and generates evaluation plots
│   ├── pub_tables.py                      # Result tables and paired comparisons
│   ├── plot_k_sweep.py                    # Plots the K sweep
│   └── report_figs.py                     # Figures for the report
├── configs/
│   ├── default.yaml                       # Default simulation, GA, LLM, and RAG config
│   └── experiments/
│       ├── pub_telesat.yaml               # Telesat 351 sats, published link rates
│       ├── pub_starlink.yaml              # Starlink shell 1 (72×22) via Hypatia satgenpy
│       ├── pub_eval.yaml                  # Main evaluation: 5 methods × loads × 3 seeds
│       ├── pub_ablation.yaml              # Ablation scenario with satellite failures
│       ├── pub_k_sweep.yaml               # Sweep over the number of candidate paths K
│       ├── pub_kb66.yaml                  # 66-satellite scenario for the knowledge base
│       └── core_leo*.yaml, k_sweep.yaml   # Earlier 40 Mbps scenarios
├── core/                                  # Data types, metrics, priority & critical flow utils
├── data/kb_pub/                           # Prebuilt 374-entry RAG KB (.jsonl); data/kb/ is for the 40 Mbps scenarios
├── docs/figures/                          # Architecture diagram, pub_eval result figures
├── experiments/
│   ├── build_kb.py, build_kb_pub.py       # Generate labeled KB entries (40 Mbps / published rates)
│   ├── ablation_pub.py, k_sweep.py        # Ablation study and K sweep
│   ├── methods.py                         # Registry: Min-delay, DQ-Dijkstra, GA-W:<name>, GA-KNN, GA-LLM-RAG
│   ├── run.py                             # Single simulation runner
│   └── sweep.py                           # Parallel experiment sweep runner
├── ga/                                    # Genetic Algorithm scheduler & operators
├── llm/                                   # OpenAI-compatible client, prompts, JSON guardrails
├── rag/                                   # StateVectorizer, FAISS KBRetriever, QdrantStore
├── routing/                               # Dijkstra baselines, candidate generator, GARouter
├── sim/                                   # LEO network simulator, priority queue, metrics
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
OPENAI_MODEL=cc/claude-sonnet-5-5
```

### Build the RAG Knowledge Base (Optional)

Prebuilt in `data/kb_pub/core_leo_kb.jsonl`. To rebuild it:

```bash
.venv/bin/python -m experiments.build_kb_pub --workers 12
```

> [!WARNING]
> This overwrites the prebuilt file. Keep the prebuilt file to use the KB behind the results above.
>
> The retriever loads every `.json`/`.jsonl` file in the KB folder, so write experimental KBs to another folder.

### Run the Evaluation & Plot Results

```bash
# Telesat: 5 methods × 3 loads × 3 seeds (results in Section 3)
.venv/bin/python -m experiments.sweep configs/experiments/pub_eval.yaml --scenarios pub_telesat --workers 12

# Starlink shell 1 (needs a Hypatia checkout; set constellation.satgenpy_path)
.venv/bin/python -m experiments.sweep configs/experiments/pub_eval.yaml --scenarios pub_starlink --loads 2 3 4 12 --workers 12

.venv/bin/python -m analysis.pub_tables results/pub_eval
.venv/bin/python -m analysis.plots results/pub_eval

# Ablation study and K sweep
.venv/bin/python -m experiments.ablation_pub --workers 12
.venv/bin/python -m experiments.k_sweep configs/experiments/pub_k_sweep.yaml --stages telesat --workers 12
```

`analysis.plots` writes `runs.csv`, `summary.csv`, `tables.md` and `plots/*.png` into the given results folder. Copy `plots/*.png` to `docs/figures/pub_eval/` to update the README figures. Existing result files are skipped, so an interrupted sweep can be resumed by re-running the same command.

### Run Tests

```bash
.venv/bin/pytest -q tests/test_build_kb.py tests/test_exp_runner.py tests/test_ga_scheduler.py \
  tests/test_knn_policy.py tests/test_llm_client.py tests/test_llm_guardrails.py \
  tests/test_llm_prompts.py tests/test_methods_llm_rag.py tests/test_prio_queue.py \
  tests/test_qdrant_retriever.py tests/test_rag_retriever.py tests/test_routing_candidates.py \
  tests/test_routing_dijkstra.py tests/test_sim_queue_failures.py \
  tests/test_sim_traffic.py tests/test_weights_policies.py
```
