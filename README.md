# PBL3 — Nâng cao chất lượng mạng truyền thông cho mạng vệ tinh kết hợp ứng dụng AI/LLM

**Đề tài:** Nâng cao chất lượng mạng truyền thông cho mạng vệ tinh quỹ đạo thấp (LEO) kết hợp ứng dụng AI/LLM.  
**Hướng tiếp cận:** Khung điều phối QoS hai tầng (**CORE-LEO** + **STR-Agent** + **Hàng đợi ưu tiên nhiều lớp**), kết hợp mô phỏng vật lý vùng tối Trái Đất (*Solar Eclipse*) và ngắt/hồi phục vệ tinh cạn pin.

---

## 1. Tổng quan & Kiến trúc hệ thống

Mạng vệ tinh LEO có topo biến đổi liên tục theo quỹ đạo, tài nguyên băng thông – hàng đợi – năng lượng hạn chế, và lưu lượng phân bố không đều theo vùng địa lý. Định tuyến ngắn nhất truyền thống (`Dijkstra`) xét từng luồng độc lập nên dễ gây dồn cục ở nút cổ chai; trong khi tối ưu thuần túy với bộ trọng số cố định khó thích nghi đồng thời khi mạng vừa quá tải, vừa sập vệ tinh, vừa đi qua vùng tối cạn pin.

Dự án xây dựng **khung điều phối hai tầng** (không cần huấn luyện lại mô hình ngôn ngữ):

```text
  Trạng thái mạng (Telemetry mỗi T_D = 60s)
  {queue_mean, n_congested_links, n_low_battery_sats, n_failed_nodes, load_ratio, ...}
         │
         ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  TẦNG TRÊN (Chiến lược) — LLM + RAG + Reflection                           │
│  • on_anomaly: bỏ qua gọi API khi mạng ổn định (< 1 ms)                    │
│  • rag.retrieve(state, k=3) → Top-3 kinh nghiệm tương tự (FAISS / Qdrant)  │
│  • Reflection: lịch sử 1–3 chu kỳ trước (trọng số → kết quả QoS thực tế)   │
│  • LLM → {delay, congestion, energy} cho 3 dịch vụ → Guardrails (fallback) │
└──────────────────────────────────────┬─────────────────────────────────────┘
                                       │ weights
                                       ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  TẦNG DƯỚI (Thực thi) — GA / GA-Hybrid + Hàng đợi ưu tiên                  │
│  • candidate_paths() → K = 5 đường ứng viên né nghẽn cho mỗi luồng         │
│  • GA vector hóa (M/M/1 + phạt QoS/tràn/pin) phân bổ mọi luồng đồng thời   │
└──────────────────────────────────────┬─────────────────────────────────────┘
                                       │ routes
                                       ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  MÔ PHỎNG VẬT LÝ (Khe dt = 1s)                                             │
│  • Topo: Hypatia (satgenpy TLE/SGP4) hoặc Walker-Kepler                    │
│  • Hàng đợi: Strict Priority 3 lớp (DS > BW > BE) hoặc FIFO                │
│  • Năng lượng: Eclipse (vùng tối không sạc) + Ngắt/hồi phục vệ tinh cạn pin│
│  • Sự cố: Hỏng nút/liên kết 2 giai đoạn                                    │
└────────────────────────────────────────────────────────────────────────────┘
```

*(Ngoài luồng điều phối theo telemetry trên, repo cũng có sẵn module `llm/intent.py` phục vụ bài toán mở rộng: chuyển đổi câu yêu cầu dịch vụ tự nhiên thành `ServiceRequest` và nhận diện luồng khẩn cấp `priority = 0`).*

---

## 2. Mô hình mô phỏng & Cơ sở tri thức RAG

### Tham số mô phỏng chính

| Thành phần | Mô tả |
|---|---|
| **Chòm sao** | Hỗ trợ đa chòm sao: **Iridium-like** (`6×11 = 66` vệ tinh, `780 km`, `86.4°`), **Telesat 1015** (`27×13 = 351` vệ tinh, `1015 km`, `98.98°`), **Starlink Shell 1** (`72×22 = 1584` vệ tinh, `550 km`, `53°`). |
| **Topo & Liên kết** | `satgenpy` (TLE + SGP4) hoặc `walker_fallback`; ISL `+Grid` (cắt qua khí quyển `< 80 km` bị loại); GSL theo góc ngẩng tối thiểu (`10°` hoặc `25°`). |
| **Độ trễ mỗi chặng** | `d/c + L/R + L·Q̄/R` (lan truyền + truyền + chờ hàng đợi), gói `L = 12.000 bit`. |
| **Hàng đợi** | Dung lượng `250 gói`/cạnh; chế độ `FIFO` hoặc `Strict Priority` 3 lớp (`delay_sensitive > bandwidth_sensitive > best_effort`), tràn thì rơi gói lớp thấp nhất trước. |
| **Pin & Vùng tối** | Tiêu thụ theo lưu lượng phát; kiểm tra vùng tối hình trụ Trái Đất (`sunlit_mask`) — vào vùng tối sạc `= 0`; tụt dưới `shutdown_soc` tự ngắt liên kết tới khi sạc đạt `recover_soc`. |
| **Lưu lượng** | Tiến trình Poisson giữa 100 thành phố lớn (`top_100`), 3 loại dịch vụ (`DS: 2 Mbps ≤ 100 ms`, `BW: 20 Mbps loss ≤ 1%`, `BE: 5 Mbps`); có kịch bản vùng nóng (`hotspot`) và sập vệ tinh 2 giai đoạn (`failure`). |

### Kho kinh nghiệm RAG (`rag/` & `data/kb/`)

- **Vector hóa trạng thái (`rag/vectorizer.py`):** Chuyển `state` mạng thành vector đặc trưng 12 chiều (hàng đợi, link nghẽn, vệ tinh pin yếu, vệ tinh hỏng, `load_ratio`, mất gói/trễ gần nhất, tỉ lệ 3 dịch vụ), chuẩn hóa Z-score và L2-normalize.
- **Hai backend truy xuất (`rag/__init__.py`, `rag/qdrant_store.py`):**
  - `faiss` (`KBRetriever`): tìm kiếm trong RAM với độ trễ `< 1 ms`, tối ưu cho sweep đa tiến trình.
  - `qdrant` (`QdrantRetriever`): Vector DB hỗ trợ cả lưu trữ đĩa local lẫn Qdrant server qua Docker (`rag.qdrant_url`).
- **Chưng cất kho ngoại tuyến (`experiments/build_kb.py`):** Chạy trên tập seed huấn luyện độc lập (`seed = 101`, tách khỏi tập test `1..5`) qua 4 biến thể kịch bản (`eclipse_east`, `eclipse_west`, `eclipse_failure`, `eclipse_low_bat`) để tạo **48 bản ghi chuẩn** trong `data/kb/core_leo_kb.jsonl`.

---

## 3. Kết quả thực nghiệm

### 3.1. Khung CORE-LEO đầy đủ với LLM + RAG thật (`core_leo_telesat`, 351 vệ tinh)

Thử nghiệm trên chòm **Telesat 1015** (`351` vệ tinh, `40 Mbps`, `eclipse` + `ngắt pin` + `hotspot`, tải `3.0`, `seed = 1`, `300 s`, không rớt sóng phủ `noroute = 0%`). Tầng trên chạy live với `cx/gpt-6-luna(high)` (`OpenAICompatClient`, `on_anomaly`, `fallback = False`):

| Phương pháp | Mất gói (`loss_rate`) | Mất do `noroute` | Vi phạm QoS | Độ trễ TB (`ms`) | Thông lượng (`Mbps`) |
|---|---|---|---|---|---|
| `Min-delay` *(định tuyến tĩnh)* | 9,29% | 0,00% | 11,84% | 58,3 | 1282,3 |
| `DQ-Dijkstra` *(STR-Agent baseline)* | 5,44% | 0,00% | 9,80% | 62,0 | 1336,8 |
| `GA-KNN` *(chỉ tra RAG, không LLM)* | 1,86% | 0,00% | 4,02% | 49,3 | 1387,3 |
| **`GA-LLM-RAG`** *(CORE-LEO đầy đủ)* | **1,78%** | **0,00%** | **3,14%** | **47,8** | **1388,5** |

- **Giảm vi phạm QoS ở mọi bậc:** `11,84%` (`Min-delay`) → `9,80%` (`DQ-Dijkstra`) → `4,02%` (`GA-KNN`) → **`3,14%` (`GA-LLM-RAG`)** (giảm **22%** so với `GA-KNN`, **68%** so với `DQ-Dijkstra`, **73%** so với `Min-delay`).
- **Độ trễ thấp nhất & Thông lượng cao nhất:** `47,8 ms` và `1388,5 Mbps`.

<p align="center">
  <img src="docs/figures/core_leo_telesat/qos_violation_rate.png" width="32%" alt="Telesat QoS violation rate" />
  <img src="docs/figures/core_leo_telesat/loss_rate.png" width="32%" alt="Telesat loss rate" />
  <img src="docs/figures/core_leo_telesat/delay_ms.png" width="32%" alt="Telesat delay" />
</p>

*(Chi tiết số liệu và 15 biểu đồ xem tại [`docs/figures/core_leo_telesat/`](docs/figures/core_leo_telesat/summary.csv)).*

---

### 3.2. Khảo sát trên chòm thưa 66 vệ tinh (`core_leo_600`, 600s, trung bình seed 1 & 2)

Khi chạy kịch bản `eclipse` + ngắt pin trên chòm thưa `66` vệ tinh (`min_elevation_deg = 8.2°`), ở tải `3.0` có tới ~8–9 vệ tinh tắt pin đồng thời gây mất vùng phủ sóng (`noroute ≈ 50%`), làm biên độ cải thiện của tầng trọng số thu hẹp lại còn ~0,3–0,7 điểm %:

| Tải | Phương pháp | Mất gói tổng | Mất do hàng đợi | Mất do `noroute` | Vi phạm QoS | Thông lượng (Mbps) | Độ trễ (ms) |
|---|---|---|---|---|---|---|---|
| **3.0** | `DQ-Dijkstra` | 53,71% | 3,88% | 49,83% | 31,39% | 707,4 | 60,6 |
| **3.0** | `GA-Fixed` / `GA-Rule` | 52,71% | 2,34% | 50,38% | 30,58% | 722,7 | 60,4 |
| **3.0** | `GA-KNN` | 52,99% | 2,23% | 50,76% | 30,59% | 718,5 | 59,6 |
| **3.0** | `GA-LLM-RAG` | 52,91% | 2,18% | 50,73% | 30,43% | 719,7 | 60,0 |
| **3.0** | **`GA-LLM`** | **52,43%** | **2,07%** | 50,37% | **29,91%** | **727,0** | **59,1** |

---

### 3.3. Tầng dưới: GA & GA lai (`GA-Hybrid`) vượt trội `DQ-Dijkstra` (890 lần chạy)

Trên 450 lần chạy giai đoạn 1 (66 vệ tinh, FIFO, trung bình 5 seed) và 440 lần chạy ablation:

| Phương pháp (`score %` = mất gói + vi phạm QoS) | `base` tải 2 | `base` tải 3 | `base` tải 4 | `failure` tải 3 | `failure` tải 4 |
|---|---|---|---|---|---|
| `DQ-Dijkstra` | 24,4 | 37,8 | 49,6 | 52,5 | 63,8 |
| `GA-Fixed` | 6,5 | 21,6 | 40,1 | 42,8 | 58,2 |
| `Greedy-K + LS` | 5,6 | 18,4 | 35,1 | 39,2 | 54,1 |
| **`GA-Hybrid`** *(gieo tham lam + đột biến 1/N + 1-opt)* | **5,7** | **17,7** | **35,2** | **39,0** | **54,0** |

- `GA-Hybrid` thắng GA thuần **0,8–4,9 điểm %** ở tải cao (`t = -3.3` đến `-90`), giảm jitter `0,8–2,3 ms` và ngang ngửa `Greedy-K + LS`.

<p align="center">
  <img src="docs/figures/ga_ablation/chain_score.png" width="48%" alt="GA ablation chain score" />
  <img src="docs/figures/phase1/timeline_failure_load2.png" width="48%" alt="Timeline failure load 2" />
</p>

---

### 3.4. Hàng đợi ưu tiên nhiều lớp & Kiểm chứng trên chòm Starlink 1584 vệ tinh

Thử nghiệm trên 960 lần chạy (`GA-Fixed`, 66 vệ tinh, trung bình 5 seed) và 72 lần chạy trên chòm **Starlink Shell 1** (`1584` vệ tinh, `40 Mbps`, 3 seed):

| Kịch bản / tải | Chế độ hàng đợi | DS vi phạm QoS | BE mất gói | Nhóm khẩn cấp vi phạm QoS | `score` |
|---|---|---|---|---|---|
| `base` / 3 | `FIFO` | 13,0% | 4,1% | 15,7% | 21,6% |
| | `Static-Prio` (DS > BW > BE) | 4,9% | 11,6% | 8,4% | 14,0% |
| | `Oracle-Crit` *(10% khẩn cấp lớp 0)* | 4,9% | 11,2% | **2,0%** | 14,0% |
| `base` / 4 | `FIFO` | 28,7% | 9,6% | 29,7% | 40,1% |
| | `Static-Prio` | 9,3% | 28,0% | 17,6% | 29,2% |
| | `Oracle-Crit` | 9,8% | 26,1% | **3,1%** | 28,6% |

Trên **Starlink 1584 vệ tinh** ở tải 4: `DQ-Dijkstra` (`score = 27,1%`, trễ `101 ms`) → `GA-Fixed` (`12,4%`) → `GA-Hybrid` (`10,9%`, trễ `61 ms`) → **`GA-Hybrid + Static-Prio` (`7,0%`, jitter `3,9 ms`)**.

<p align="center">
  <img src="docs/figures/priority/summary.png" width="48%" alt="Priority queue summary" />
  <img src="docs/figures/starlink/chain_score.png" width="48%" alt="Starlink chain score" />
</p>

---

## 4. Cấu trúc thư mục

```text
core/            Hợp đồng dữ liệu dùng chung (ServiceRequest, Flow, Weights, NetworkView, EpochRecord)
configs/         default.yaml + configs/experiments/*.yaml (base, failure, hotspot, core_leo, core_leo_telesat, starlink, telesat...)
topology/        Sinh topo bằng satgenpy hoặc Walker-Kepler dự phòng; cache .npz; top_100 trạm mặt đất
sim/             Mô phỏng khe 1s, lưu lượng Poisson, hàng đợi FIFO/Strict-Priority, năng lượng + Eclipse/Shutdown, sự cố, metrics
routing/         Dijkstra (Min-hop, Min-delay, DQ-Dijkstra), đường ứng viên K=5, mô hình tải M/M/1, GARouter, SimpleAssign
ga/              GA vector hóa (numpy), khởi tạo tham lam + tìm kiếm cục bộ 1-opt (GA-Hybrid), bench
weights/         Bộ sinh trọng số: Fixed, RuleBased, RuleCong, KNNWeights, LLMWeights
llm/             Client (Anthropic / OpenAI-compat / Ollama / Fake) có cache đĩa & log JSONL, prompts, guardrails, intent, demo
rag/             StateVectorizer (12-dim Z-score + L2), KBRetriever (FAISS), QdrantRetriever (Qdrant Vector DB)
data/kb/         Kho kinh nghiệm mạng offline (core_leo_kb.jsonl)
experiments/     Registry phương pháp (methods.py), chạy đơn (run.py), quét song song (sweep.py), sinh KB (build_kb.py)
analysis/        Tổng hợp CSV và vẽ biểu đồ (plots.py, ga_ablation.py, queue_prio.py, sensitivity.py)
docs/figures/    Kết quả CSV và biểu đồ theo từng thí nghiệm
tests/           Bộ kiểm thử pytest cho từng module
```

---

## 5. Cài đặt & Chạy thực nghiệm

Yêu cầu: **Python 3.10+**, Linux/WSL2. (Nếu có `satgenpy` của Hypatia thì gắn vào venv; mặc định các kịch bản `core_leo` dùng `walker_fallback` chạy độc lập hoàn toàn).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # điền OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL (hoặc ANTHROPIC_API_KEY)
```

### Chạy kiểm thử & mô phỏng

```bash
# 1. Chạy unit test (các module không phụ thuộc satgenpy)
.venv/bin/python -m pytest tests/test_sim_eclipse_shutdown.py tests/test_sim_queue_energy_failures.py \
  tests/test_rag_retriever.py tests/test_qdrant_retriever.py tests/test_knn_policy.py \
  tests/test_methods_llm_rag.py tests/test_build_kb.py tests/test_weights_policies.py \
  tests/test_llm_client.py tests/test_llm_prompts.py tests/test_llm_guardrails.py -q

# 2. Sinh lại kho kinh nghiệm RAG (trên tập seed huấn luyện 101+)
.venv/bin/python -m experiments.build_kb --loads 1 2 3 --seeds 101 --duration 240 --workers 12

# 3. Chạy thực nghiệm CORE-LEO trên Telesat (dùng FAISS hoặc Qdrant)
.venv/bin/python -m experiments.sweep configs/experiments/core_leo_telesat_eval.yaml --workers 4
# Hoặc dùng Qdrant Vector DB:
.venv/bin/python -m experiments.sweep configs/experiments/core_leo_telesat_eval.yaml --set rag.index=qdrant --workers 1

# 4. Xuất bảng CSV & biểu đồ
.venv/bin/python -m analysis.plots results/core_leo_telesat
```

---

## Tài liệu tham khảo

- **CORE-LEO:** Y. Jiang et al., *A RAG-Enhanced Bi-Level Cognitive Orchestration Framework for LEO Satellite Networks*, arXiv:2606.15076.
- **STR-Agent:** B. Lu et al., *STR-Agent: An LLM-Driven Agent for QoS-Aware Routing in LEO Satellite Networks*, arXiv:2609.20347.
- **Hypatia:** S. Kassing et al., *Exploring the "Internet from space" with Hypatia*, ACM IMC 2020.
