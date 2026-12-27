# Nâng cao chất lượng mạng truyền thông cho mạng vệ tinh kết hợp ứng dụng AI/LLM

**CORE-LEO: Two-Level LLM + RAG + Genetic Algorithm Routing for LEO Satellite Networks**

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

The proposed system is compared against two Dijkstra baselines:

| Method | Level 1 (Weight / Priority Policy) | Level 2 (Path Routing) |
| :--- | :--- | :--- |
| **`Min-delay`** | None | Shortest-path Dijkstra (propagation delay) |
| **`DQ-Dijkstra`** | None | Delay + Queue-aware Dijkstra |
| **`GA-LLM-RAG`** (proposed) | LLM + RAG (`FAISS`/`Qdrant`) + 3-epoch Reflection | Genetic Algorithm ($K=5$ candidates) |

---

## 3. Experimental Results

Each method is run at `load_scale` ∈ {2, 3, 4} with seeds {1, 2, 3} (`duration: 300 s`, `decision_epoch: 60 s`, eclipse shadow + battery hysteresis `0.15 / 0.25`, regional hotspots). The GA time limit is disabled (`ga.time_limit_s: null`) so the GA runs the full number of generations and results do not depend on CPU load. Tables report `load_scale: 3`, mean ± std over 3 seeds.

### Telesat 351 satellites (`core_leo_telesat_nolimit`)

`27 planes × 13 sats`, `isl_rate_mbps: 40`.

| Method | Packet Loss Rate ↓ | QoS Violation Rate ↓ | Avg Delay (ms) ↓ | Throughput (Mbps) ↑ | LLM decide (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Min-delay`** | 9.57 ± 0.26% | 11.47 ± 0.43% | 57.83 | 1244.2 | – |
| **`DQ-Dijkstra`** | 4.81 ± 0.75% | 9.60 ± 0.17% | 60.66 | 1309.4 | – |
| **`GA-LLM-RAG`** | **0.79 ± 0.06%** | **2.47 ± 0.46%** | **45.43** | **1364.9** | 2.29 |

### Starlink shell 1, 1584 satellites (`core_leo_starlink_eval`)

`72 planes × 22 sats`, 550 km, 53°, topology generated with Hypatia `satgenpy` (TLE + SGP4), same traffic/energy settings as Telesat.

| Method | Packet Loss Rate ↓ | QoS Violation Rate ↓ | Avg Delay (ms) ↓ | Throughput (Mbps) ↑ | LLM decide (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Min-delay`** | 7.52 ± 0.51% | 11.43 ± 0.10% | 66.33 | 1272.2 | – |
| **`DQ-Dijkstra`** | 4.16 ± 0.38% | 9.87 ± 0.74% | 67.56 | 1318.6 | – |
| **`GA-LLM-RAG`** | **0.80 ± 0.14%** | **3.21 ± 0.06%** | **49.77** | **1364.7** | 4.25 |

**Key Takeaways:**
- **`GA-LLM-RAG` vs `Min-delay`:** **−92% / −89%** packet loss (Telesat / Starlink), **−78% / −72%** QoS violations, **−21% / −25%** average delay and **+10% / +7%** throughput.
- **`GA-LLM-RAG` vs `DQ-Dijkstra`:** **−84% / −81%** packet loss and **−74% / −67%** QoS violations, with lower delay on both constellations.
- **Across loads:** loads ×2 and ×4 show the same trend; at ×4 packet loss drops from 14.8% to 3.2% (Telesat) and from 11.5% to 2.0% (Starlink) compared with `Min-delay`.
- **LLM robustness:** 0/90 decision epochs fell back to fixed weights; a decision takes 2.3 s (Telesat) and 4.3 s (Starlink) on average, well under the 60 s epoch.

### Visual Comparison (Telesat, mean ± std vs load)

| Packet Loss Rate | QoS Violation Rate |
| :---: | :---: |
| ![Loss Rate](docs/figures/core_leo_telesat/loss_rate.png) | ![QoS Violation Rate](docs/figures/core_leo_telesat/qos_violation_rate.png) |

| Average Delay (ms) | Throughput (Mbps) |
| :---: | :---: |
| ![Delay](docs/figures/core_leo_telesat/delay_ms.png) | ![Throughput](docs/figures/core_leo_telesat/throughput_mbps.png) |

Starlink figures (same layout) are in [`docs/figures/core_leo_starlink/`](docs/figures/core_leo_starlink/).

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
│       ├── core_leo_telesat_nolimit.yaml # 3 loads × 3 seeds, no GA time limit
│       ├── core_leo_starlink.yaml      # Starlink shell 1 (72×22) via Hypatia satgenpy
│       └── core_leo_starlink_eval.yaml # 3 loads × 3 seeds on Starlink
├── core/                       # Data types, metrics, priority & critical flow utils
├── data/kb/                    # Prebuilt 48-entry multi-scenario RAG KB (.jsonl)
├── docs/figures/               # Architecture diagram, core_leo_telesat & core_leo_starlink figures
├── experiments/
│   ├── build_kb.py             # Generates labeled KB entries across stress scenarios
│   ├── methods.py              # Method registry: Min-delay, DQ-Dijkstra, GA-LLM-RAG
│   ├── run.py                  # Single simulation runner
│   └── sweep.py                # Parallel experiment sweep runner
├── ga/                         # Genetic Algorithm scheduler & operators
├── llm/                        # OpenAI-compatible client, prompts, JSON guardrails
├── rag/                        # StateVectorizer, FAISS KBRetriever, QdrantStore
├── routing/                    # Dijkstra baselines, candidate generator, GARouter
├── sim/                        # LEO network simulator, priority queue, eclipse energy
├── tests/                      # Unit & integration test suite
├── topology/                   # Constellation loaders (Walker fallback & Hypatia)
├── viz/                        # 3D Cesium viewer: trace recorder, CZML export, local server
└── weights/                    # WeightPolicy implementations (LLM policy, fixed fallback)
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

### Run the Evaluation & Plot Results
```bash
# Telesat: 3 loads × 3 seeds (results in Section 3)
.venv/bin/python -m experiments.sweep configs/experiments/core_leo_telesat_nolimit.yaml --workers 8
.venv/bin/python -m analysis.plots results/core_leo_telesat_nolimit

# Starlink shell 1 (needs a Hypatia checkout; set constellation.satgenpy_path)
.venv/bin/python -m experiments.sweep configs/experiments/core_leo_starlink_eval.yaml --workers 8
.venv/bin/python -m analysis.plots results/core_leo_starlink_eval
```
`analysis.plots` writes `runs.csv`, `summary.csv`, `tables.md` and `plots/*.png` into the given results folder. Copy `plots/*.png` to `docs/figures/<scenario>/` to update the README figures. Existing result files are skipped, so an interrupted sweep can be resumed by re-running the same command.

### 3D Visualization (CesiumJS)
Re-runs one scenario with a trace recorder and opens an interactive 3D globe: satellites coloured by
battery level (grey = shut down), ISLs coloured by load, the Earth's shadow cylinder, hotspot ground
stations, six sample flow paths, and a side panel with per-slot metrics plus the LLM weights and
reasoning of the current epoch. Switch methods in the panel to compare them at the same moment.
```bash
# Telesat ×3, seed 1: Min-delay, DQ-Dijkstra, GA-LLM-RAG (~1.5 min; LLM replies come from llm_cache/)
.venv/bin/python -m viz.export --scenario core_leo_telesat --load 3 --seed 1 --serve
# Starlink: show only loaded ISLs to keep the browser fast
.venv/bin/python -m viz.export --scenario core_leo_starlink --load 3 --seed 1 --isl loaded
# re-open an exported run later
.venv/bin/python -m viz.serve core_leo_telesat_load3_seed1
```
Output goes to `results/viz/<name>/`. The viewer loads CesiumJS from a CDN, so it needs an Internet
connection. Without a token it uses the NaturalEarthII imagery bundled with CesiumJS; set
`CESIUM_ION_TOKEN=<token>` in `.env` to use Cesium ion satellite imagery. The trace recorder only reads
the simulator state, so traced runs give the same results as `experiments.run`.

### Run Tests
```bash
.venv/bin/pytest -q tests/test_build_kb.py tests/test_exp_runner.py tests/test_ga_scheduler.py \
  tests/test_knn_policy.py tests/test_llm_client.py tests/test_llm_guardrails.py \
  tests/test_llm_prompts.py tests/test_methods_llm_rag.py tests/test_prio_queue.py \
  tests/test_qdrant_retriever.py tests/test_rag_retriever.py tests/test_routing_candidates.py \
  tests/test_routing_dijkstra.py tests/test_sim_eclipse_shutdown.py \
  tests/test_sim_queue_energy_failures.py tests/test_sim_traffic.py tests/test_weights_policies.py
```
