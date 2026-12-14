# PBL3 — Nâng cao chất lượng mạng truyền thông cho mạng vệ tinh kết hợp ứng dụng AI/LLM

**Tên đề tài chính thức:** Nâng cao chất lượng mạng truyền thông cho mạng vệ tinh kết hợp ứng dụng AI/LLM.
**Hướng tiếp cận:** định tuyến QoS cho mạng vệ tinh LEO bằng khung hai tầng (tầng dưới tối ưu chọn đường, tầng trên LLM + RAG hiểu yêu cầu và trạng thái mạng).

Mạng vệ tinh quỹ đạo thấp (LEO) có topo thay đổi liên tục. Tài nguyên trên vệ tinh (băng thông, hàng đợi, năng lượng) hạn chế, và lưu lượng phân bố không đều. Vì vậy định tuyến tĩnh kiểu Dijkstra khó giữ được chất lượng dịch vụ (QoS). Khi mạng quá tải còn có thêm một vấn đề: **không phải luồng nào cũng quan trọng như nhau**. Kênh cứu hộ hay y tế từ xa cần được giữ chất lượng trước một luồng đồng bộ dữ liệu, và thông tin này chỉ có trong **lời yêu cầu của người dùng**.

Dự án xây dựng một **khung hai tầng** và đánh giá bằng mô phỏng:

- **Tầng dưới (thực thi):**
  - Bộ gán đường có xét tải (GA) chọn đường cho mọi luồng cùng lúc, tính cả tải mà chính các luồng sẽ gây ra.
  - **Hàng đợi ưu tiên** trên mỗi liên kết phục vụ lớp cao trước.
- **Tầng trên (hiểu ý định):** LLM (Claude Opus 5.5) kết hợp RAG đọc yêu cầu bằng ngôn ngữ tự nhiên và chuyển thành `ServiceRequest` (nguồn, đích, loại dịch vụ, tốc độ, hạn trễ, **mức ưu tiên**). Luồng được nhận ra là khẩn cấp sẽ vào lớp ưu tiên cao nhất.

Dự án không có bước huấn luyện mô hình nào.

---

## 1. Kiến trúc

```
 Yêu cầu dịch vụ        ┌──────────────────────────────────────────────┐
 (ngôn ngữ tự nhiên)    │  TẦNG TRÊN – LLM + RAG                        │
 "Đội cứu hộ ở Manila   │  rag.retrieve(câu)  → k câu mẫu có nhãn       │
  cần kênh thoại khẩn   │  intent.parse(câu)  → ServiceRequest          │
  cấp về Tokyo" ───────►│     {src, dst, service, rate, max_delay,      │
                        │      priority: 0 nếu khẩn cấp}                │
                        │  guardrails         → lỗi ⇒ ưu tiên theo DV   │
                        └───────────────────────┬──────────────────────┘
                                                │ luồng (đã gán priority)
                        ┌───────────────────────▼──────────────────────┐
                        │  TẦNG DƯỚI – thực thi                         │
                        │  candidate_paths() → K đường / luồng          │
                        │  GA / bộ gán có xét tải → đường cho mỗi luồng │
                        └───────────────────────┬──────────────────────┘
                                                │ routes
                        ┌───────────────────────▼──────────────────────┐
                        │  MÔ PHỎNG (khe 1 s)                           │
                        │  topo (Hypatia satgenpy) + HÀNG ĐỢI ƯU TIÊN   │
                        │  + năng lượng + sự cố → metrics, trạng thái   │
                        └──────────────────────────────────────────────┘
```

Nguyên tắc:
- LLM không quyết định từng gói tin hay từng đường đi. Intent được gọi **một lần cho mỗi yêu cầu**, có cache.
- Mọi phương pháp dùng **chung** tầng dưới, chung topo, luồng và sự cố khi cùng seed. Các phương pháp chỉ khác nhau ở cách gán ưu tiên hoặc trọng số.
- Mọi đầu ra của LLM đi qua guardrails: parse JSON theo schema, kiểm tra miền giá trị. Lỗi thì quay về mặc định và ghi `fallback=True`.

### Mô hình mô phỏng

| Thành phần | Mô tả |
|---|---|
| Chòm sao | Walker cấu hình được. Mặc định 6×11 = 66 vệ tinh, 780 km, 86,4°, **Walker-Star** (Walker-Delta với 66 vệ tinh mất sóng 34% thời gian, Star chỉ 0,4%). Có sẵn config Telesat 1015 (351 vệ tinh) và Starlink lớp vỏ 1 |
| Topo | satgenpy của Hypatia (TLE + SGP4), dự phòng bằng quỹ đạo Kepler; ISL dạng +Grid, GSL theo góc ngẩng ≥ 10° |
| Độ trễ mỗi chặng | `d/c + L/R + L·Q/R` (lan truyền + truyền + chờ hàng đợi) |
| Liên kết, hàng đợi | 80 Mbps (Telesat, Starlink: 40 Mbps, hiệu chỉnh để có nghẽn), 250 gói, tràn thì mất gói; FIFO hoặc ưu tiên chặt nhiều lớp |
| Lưu lượng | Poisson giữa các cặp thành phố lớn, 3 loại dịch vụ: `delay_sensitive` (DS), `bandwidth_sensitive` (BW), `best_effort` (BE); có vùng nóng |
| Năng lượng | Pin mỗi vệ tinh, tiêu thụ khi truyền, sạc đều mỗi khe, ngưỡng an toàn |
| Sự cố | Hai giai đoạn: hỏng 1 vệ tinh, sau đó hỏng đồng loạt ~14% số vệ tinh |
| Thời gian | Khe 1 s, chu kỳ quyết định 60 s, mỗi lần chạy 600 s |

Chỉ số đo: độ trễ, jitter, tỉ lệ mất gói (tách do tràn hàng đợi và do không có đường), thông lượng, hiệu quả năng lượng (Mb/J), số chặng, tỉ lệ vi phạm QoS theo từng dịch vụ, QoS của nhóm luồng khẩn cấp, thời gian ra quyết định. Điểm tổng hợp `score` = mất gói + vi phạm QoS (điểm %).

### Tầng dưới

- **Đường ứng viên:** K = 5 đường mỗi luồng (K đường ngắn nhất theo độ trễ, tìm lại sau khi tăng trọng số cạnh nghẽn có tính tải dự kiến, thêm biến thể nhiễu).
- **GA:** nhiễm sắc thể là mảng chỉ số đường. Fitness = Σ w[s]·(trễ, nghẽn, năng lượng) đã chuẩn hóa + phạt (vi phạm QoS, tràn hàng đợi, pin dưới ngưỡng); tải được ước lượng bằng mô hình M/M/1. Cài bằng numpy vector hóa (50 luồng ~0,13 s).
- **GA lai (`GA-Hybrid`):** GA ở trên thêm ba cải tiến: gieo nghiệm tham lam vào quần thể đầu (nhờ giữ cá thể tốt nhất nên không bao giờ kém tham lam), đột biến 1/N, và tìm kiếm cục bộ 1-opt trên lời giải cuối. Bật bằng khóa `ga.hybrid` hoặc dùng tên phương pháp.
- **Baseline:** Min-hop, Min-delay, DQ-Dijkstra (Dijkstra có tính hàng đợi), và các bộ gán đơn giản trên cùng ứng viên: Cand0, Random-K, Greedy-K, Greedy-K + tìm kiếm cục bộ (LS).

---

## 2. Cấu trúc thư mục

```
core/            hợp đồng dữ liệu dùng chung (ServiceRequest, Flow, Weights, NetworkView, ...)
configs/         default.yaml (mọi tham số) + experiments/*.yaml (mỗi thí nghiệm một file)
topology/        sinh topo bằng satgenpy hoặc Walker dự phòng; cache .npz
sim/             mạng theo khe, lưu lượng, hàng đợi (FIFO/ưu tiên), năng lượng, sự cố, metrics, engine
routing/         Dijkstra (3 biến thể), đường ứng viên, mô hình tải, GARouter, bộ gán đơn giản
ga/              GA vector hóa, tham lam + tìm kiếm cục bộ (GA lai), bench
weights/         bộ sinh trọng số: Fixed, RuleBased, RuleCong, KNNWeights, LLMWeights
llm/             client (Anthropic/OpenAI-compat/Ollama, cache), prompts, guardrails, intent, demo
rag/             kho kinh nghiệm (FAISS / Qdrant Vector DB + StateVectorizer)
experiments/     registry phương pháp, chạy một lần, quét song song, probe, build_kb
analysis/        bảng tổng hợp và hình
docs/figures/    hình kết quả
tests/           pytest cho mọi module
```

## 3. Cài đặt và chạy

Yêu cầu: Python 3.12, Ubuntu/WSL2. Hypatia (`satgenpy`) cài theo hướng dẫn của repo `snkas/hypatia` rồi gắn vào venv bằng file `.pth`. Nếu không có satgenpy, mô phỏng tự dùng topo Walker dự phòng.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # điền ANTHROPIC_API_KEY nếu dùng tầng LLM

.venv/bin/python -m pytest tests -q                       # ~313 test, ~45 s
.venv/bin/python -m sim.smoke --load 0.5 1 2              # mô phỏng nhanh
.venv/bin/python -m experiments.run --method GA-Fixed --load 2 --seed 1 --scenario failure
.venv/bin/python -m experiments.sweep configs/experiments/phase1.yaml   # quét nhiều phương pháp × tải × seed
.venv/bin/python -m analysis.plots results/phase1         # bảng + hình
.venv/bin/python -m llm.demo --intent --priority          # xem trước prompt, không gọi API
```

Thêm một phương pháp mới = thêm một dòng vào `METHODS` trong `experiments/methods.py`. Chế độ hàng đợi viết dạng `<phương pháp>@<chế độ>`, ví dụ `GA-Fixed@Static-Prio`.

---

## 4. Kết quả đã đạt được

Mọi số liệu dưới đây lấy từ mô phỏng, trung bình 5 seed, so sánh theo cặp seed (t-test cặp). Tải 1 ≈ 60 luồng đồng thời; tải 2 đã quá tải rõ.

### 4.1. Gán đường có xét tải thắng Dijkstra (450 lần chạy)

| Kịch bản | DQ-Dijkstra: mất gói / vi phạm QoS | GA-Fixed: mất gói / vi phạm QoS |
|---|---|---|
| base, tải 2 | 6,1% / 18,3% | **1,5% / 5,0%** |
| base, tải 4 | 16,7% / 32,9% | **11,7% / 28,4%** |

- GA thắng DQ-Dijkstra ở mọi kịch bản (base, failure, hotspot) từ tải 1 trở lên. DQ-Dijkstra có đỉnh mất gói ở đầu mỗi chu kỳ (mọi luồng cùng dồn sang một đường), GA tránh được.
- Cái giá: thêm 0,1–0,4 chặng, hiệu quả năng lượng giảm 2–6%, mỗi lần định tuyến 40–170 ms (DQ: 1–3 ms).
- Có một mức sàn ~1,4% mất gói "không có đường" do lỗ phủ sóng của 66 vệ tinh; mọi phương pháp đều chịu.

### 4.2. Lợi ích đến từ ứng viên né nghẽn và gán có xét tải, không phải từ tiến hóa (440 lần chạy)

![Ablation tầng dưới](docs/figures/ga_ablation/chain_score.png)

| Phương pháp (score %) | base tải 2 | base tải 3 | base tải 4 | failure tải 3 | failure tải 4 |
|---|---|---|---|---|---|
| DQ-Dijkstra | 24,4 | 37,8 | 49,6 | 52,5 | 63,8 |
| GA-Fixed | 6,5 | 21,6 | 40,1 | 42,8 | 58,2 |
| Greedy-K + LS | 5,6 | 18,4 | 35,1 | 39,2 | 54,1 |
| **GA lai (GA-Hybrid)** | 5,7 | **17,7** | 35,2 | **39,0** | **54,0** |

- Cùng K = 5 ứng viên và cùng fitness, gán tham lam + tìm kiếm cục bộ tốt hơn GA 0,9–5,0 điểm ở mọi ô tải ≥ 2 (t từ −2,8 đến −21), với cả hàng đợi FIFO lẫn ưu tiên.
- Lời giải GA chưa hội tụ: chạy 1-opt tiếp từ lời giải GA làm 66% số luồng đổi đường. GA chạy lâu hơn (200 thế hệ) chỉ cải thiện 0,5–1,5 điểm.
- Chọn ứng viên ngẫu nhiên thì kém cả Dijkstra. Như vậy cái quyết định là **gán có xét tương tác tải**.
- **GA lai sửa được điểm yếu của GA:** thắng GA thuần 0,8–4,9 điểm với hàng đợi FIFO và 0,4–4,2 điểm với Static-Prio (t từ −3,3 đến −90), jitter giảm 0,8–2,3 ms; ngang Greedy-K + LS (thấp hơn ở 12/16 ô, trung bình ~0,2 điểm, từng ô không có ý nghĩa thống kê). Trong ba cải tiến, tìm kiếm cục bộ đóng góp nhiều nhất, gieo nghiệm tham lam thứ hai, đột biến 1/N ít nhất. Thời gian chọn đường 0,14–1,5 s mỗi đầu chu kỳ.

### 4.3. Trọng số chọn đường gần như không có đòn bẩy

Lưới 12 bộ trọng số `{delay, congestion, energy}` × 2 kịch bản × tải 1–4 × 3 seed × 3 cấu hình GA: kể cả khi chọn bộ tốt nhất sau khi đã biết kết quả (oracle), khoảng cách chỉ ≤ ~1 điểm, nhỏ hơn nhiễu giữa các seed 2–10 lần. Luật thích nghi (GA-Rule, GA-Rule-Cong) cũng chỉ ngang GA-Fixed. Lý do: hàng đợi FIFO và nút cổ chai ISL chung, nên mọi núm chỉ tác động lên việc chọn đường đều yếu. ⇒ **Không nên giao cho LLM việc sinh trọng số**; phần này chỉ giữ lại làm ablation.

### 4.4. Hàng đợi ưu tiên là đòn bẩy thật, và giá trị nằm ở intent (960 lần chạy)

![Tổng hợp hàng đợi ưu tiên](docs/figures/priority/summary.png)

Các chế độ: **FIFO**; **Static-Prio** (DS > BW > BE); **Oracle-Crit** (10% luồng khẩn cấp thật vào lớp cao nhất, mô phỏng một tầng intent hoàn hảo); **Wrong-Prio** (gán ngược).

GA-Fixed, trung bình 5 seed (%):

| Kịch bản / tải | Chế độ | DS vi phạm QoS | BE mất gói | Khẩn cấp vi phạm QoS | score |
|---|---|---|---|---|---|
| base / 3 | FIFO | 13,0 | 4,1 | 15,7 | 21,6 |
| | Static-Prio | 4,9 | 11,6 | 8,4 | 14,0 |
| | Oracle-Crit | 4,9 | 11,2 | **2,0** | 14,0 |
| base / 4 | FIFO | 28,7 | 9,6 | 29,7 | 40,1 |
| | Static-Prio | 9,3 | 28,0 | 17,6 | 29,2 |
| | Oracle-Crit | 9,8 | 26,1 | **3,1** | 28,6 |
| failure / 3 | Static-Prio | 15,4 | 29,7 | 16,9 | 34,3 |
| | Oracle-Crit | 15,3 | 27,4 | **6,8** | 33,2 |

- **Static-Prio so với FIFO:** score giảm 7,5–11 điểm ở tải 3–4; lớp BE trả giá (mất gói tăng 8–24 điểm). Tổng thông lượng gần như không đổi: ưu tiên chỉ phân phối lại chất lượng.
- **Oracle-Crit so với Static-Prio:** vi phạm QoS của nhóm khẩn cấp giảm thêm 6–10 điểm ở tải 3 và 14–17 điểm ở tải 4 (t = 9–23), các luồng còn lại chỉ chịu thêm 0,2–1,2 điểm. Không luật nào dựa trên loại dịch vụ làm được điều này: chỉ tầng hiểu yêu cầu mới biết luồng nào khẩn cấp.
- Đổi bản đồ dịch vụ → lớp theo tình huống chỉ lợi ≤ 1 điểm; gán sai (Wrong-Prio) hại rõ (+2 đến +15 điểm). Vì vậy intent chỉ được phép **nâng** một luồng lên lớp khẩn cấp.
- Kết luận lặp lại trên chòm sao lớn **Telesat 1015 (351 vệ tinh)**: GA thắng DQ, Static-Prio gần như xóa vi phạm của DS, Oracle-Crit giảm vi phạm nhóm khẩn cấp từ 8,3% xuống 0,8% ở tải 4.

### 4.5. Kết luận đứng vững trên ba chòm sao (Starlink lớp vỏ 1, 72 lần chạy)

Chòm Starlink lớp vỏ 1 theo tham số của Hypatia: 72×22 = 1584 vệ tinh, 550 km, 53°, góc ngẩng 25°, 100 trạm mặt đất, liên kết 40 Mbps (80 Mbps gần như không nghẽn). Trung bình 3 seed, score (%):

| Phương pháp | tải 1 | tải 2 | tải 3 | tải 4 |
|---|---|---|---|---|
| DQ-Dijkstra | 6,5 | 14,0 | 21,5 | 27,1 |
| GA-Fixed | 1,6 | 3,8 | 8,1 | 12,4 |
| Greedy-K + LS | 1,5 | 3,9 | 6,9 | 11,2 |
| GA lai | 1,5 | 3,6 | 7,3 | 10,9 |
| GA lai + Static-Prio | 1,2 | 2,5 | 4,2 | **7,0** |

- Gán trên ứng viên vượt xa DQ-Dijkstra: ở tải 4 score 10,9% so với 27,1%, độ trễ 61 ms so với 101 ms.
- GA lai thắng GA thuần ở tải cao (−0,8 điểm ở tải 3, −1,5 ở tải 4, t = −4,1), ngang Greedy-K + LS (chênh dưới 0,4 điểm).
- Hàng đợi ưu tiên vẫn là đòn bẩy lớn nhất (tải 4: score 10,9 → 7,0, jitter 8,1 → 3,9 ms). Oracle-Crit giảm vi phạm QoS của nhóm khẩn cấp từ 5,2% (Static-Prio) xuống 1,5% ở tải 4, các luồng còn lại chỉ chịu thêm 0,6 điểm.
- Cùng với chòm 66 vệ tinh và Telesat 1015 (351 vệ tinh), các kết luận chính giữ nguyên khi đổi chòm sao. Hình: `docs/figures/starlink/`.

### 4.6. Hạ tầng LLM, RAG & Kịch bản CORE-LEO (Eclipse + Pin)

- **Client & Guardrails:** Hỗ trợ `AnthropicClient`, `OpenAICompatClient` (`OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` trong `.env`), `OllamaClient` và `FakeClient`; tự động cache đĩa, log JSONL và fallback về `FixedWeights` khi lỗi.
- **Vật lý Eclipse & Ngắt pin (`sim/energy.py`, `sim/engine.py`):** Hỗ trợ tùy chọn vùng tối Trái Đất (`eclipse_enabled`) và ngắt/hồi phục vệ tinh cạn pin (`shutdown_soc` / `recover_soc`) trong kịch bản [configs/experiments/core_leo.yaml](configs/experiments/core_leo.yaml).
- **RAG (`rag/`) & Baseline KNN (`weights/knn_policy.py`):** Cài `KBRetriever` (FAISS) và `QdrantRetriever` (`rag.index: qdrant`, hỗ trợ local disk & server), cùng script chưng cất kho kinh nghiệm ngoại tuyến [experiments/build_kb.py](experiments/build_kb.py) đã sinh 48 bản ghi đa kịch bản vào `data/kb/core_leo_kb.jsonl`.
- **Chạy thử live (`core_leo`, tải 2, seed 1, 300 s):** `GA-LLM-RAG` (`cx/gpt-6-luna(high)`, `on_anomaly`) đạt `fallback = False`, giảm mất gói xuống **28,70%** và nâng thông lượng lên **668,9 Mbps** (so với `DQ-Dijkstra`: 30,79% / 649,3 Mbps; `GA-Fixed`: 28,82% / 667,7 Mbps; `GA-KNN`: 29,17% / 664,5 Mbps). Hình: `docs/figures/core_leo/`.

### Hạn chế đã biết

- Mô phỏng mức luồng theo khe 1 s: hàng đợi gần như nhị phân (rỗng hoặc đầy) vì một khe phục vụ ~6 667 gói so với dung lượng 250. Không đo được đảo thứ tự gói.
- GA và bộ gán tham lam tối ưu trên mô hình M/M/1 tải trung bình, mô hình này không biết lớp ưu tiên.
- Lớp DS chưa có ràng buộc mất gói, nên DS mất nhiều gói vẫn có thể "đạt QoS". Báo cáo dùng thêm `score_eq` (mỗi dịch vụ có trọng số ngang nhau).
- Starlink mới chạy kịch bản cơ bản với 3 seed (danh sách nút hỏng hiện viết cho chòm 66). Trên chòm này, sinh đường ứng viên (networkx) chiếm phần lớn thời gian định tuyến: tới vài chục giây mỗi đầu chu kỳ ở tải 4, vẫn kịp với chu kỳ 60 s nhưng cần tối ưu.

---

## 5. Hướng giải quyết tiếp theo

1. **Chốt tầng dưới.** Đã có GA lai (mục 4.2, 4.5). Còn lại: bật GA lai làm mặc định, chạy lại các baseline bằng bộ gán mới, đo lại lưới trọng số với GA lai để khẳng định kết luận 4.3. Chốt cấu hình baseline mặc định (Static-Prio) và thêm ràng buộc mất gói cho DS.
2. **Tầng intent (trọng tâm).** LLM đọc yêu cầu ngôn ngữ tự nhiên → `ServiceRequest`, gán `priority = 0` cho luồng khẩn cấp. Đo theo sàn và trần:
   - sàn: Static-Prio (không có intent); trần: Oracle-Crit;
   - đóng góp của LLM = phần khoảng cách giữa sàn và trần lấy lại được;
   - so với các baseline rẻ hơn: luật từ khóa, KNN trên embedding, LLM không có RAG.
3. **Dữ liệu intent.** Xây `data/intents/` (câu yêu cầu có nhãn, nhóm kiểm tra nhãn tập test), có cả câu "gấp" nhưng không khẩn cấp để đo precision. Độ chính xác tính khi đúng cả nguồn, đích và loại dịch vụ, cộng precision/recall của nhãn khẩn cấp; so sánh zero-shot và few-shot.
4. **RAG.** Kho câu mẫu có nhãn (FAISS + `all-MiniLM-L6-v2`) làm few-shot động, tách tập xây kho khỏi tập test. So sánh then chốt: LLM + RAG với KNN trên cùng kho.
5. **Thí nghiệm đầy đủ và ablation.** Nhiều seed, nhiều mức tải, kịch bản sự cố và vùng nóng. Báo cáo cả cái giá: lớp thấp bị thiệt, độ trễ và chi phí gọi LLM, tác hại khi gán nhầm. LLM thua ở kịch bản nào vẫn báo cáo.
6. **Tùy chọn.** Tăng tốc sinh đường ứng viên cho chòm lớn, thêm kịch bản sự cố và vùng nóng cho Starlink, kiểm chứng mức gói bằng ns-3 (Hypatia ns3-sat-sim), demo: gõ yêu cầu → luồng được gán ưu tiên → QoS thay đổi.
7. Báo cáo, slide, demo.

---

## Tài liệu tham khảo

- **STR-Agent:** *An LLM-Driven Agent for QoS-Aware Routing in LEO Satellite Networks*, arXiv:2609.20347. Ba loại dịch vụ, mô hình độ trễ, DQ-Dijkstra, LLM hiểu yêu cầu ngôn ngữ tự nhiên, luật Reflection.
- **CORE-LEO:** *A RAG-Enhanced Bi-Level Cognitive Orchestration Framework for LEO Satellite Networks*, arXiv:2606.15076. Kiến trúc hai tầng LLM → GA, RAG, sinh đường ứng viên, mô hình năng lượng, sự cố hai giai đoạn, baseline RAG + KNN.
- **Hypatia:** Kassing et al., *Exploring the "Internet from space" with Hypatia*, IMC 2020 (github.com/snkas/hypatia). Sinh topo LEO (satgenpy), mô phỏng mức gói (ns3-sat-sim).
