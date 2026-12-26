# Experimental Design — Thiết Kế Thực Nghiệm

> Đây là **bản thiết kế thi công cụ thể** gồm kịch bản chạy, danh sách baseline, bộ chỉ số đo và bảng ablation để kiểm chứng trực tiếp các mục tiêu trong `problem_formulation.md`.

---

## 1. Bốn Câu Hỏi Nghiên Cứu (RQs)

| RQ | Câu hỏi cần kiểm chứng | Bảng / Hình |
| :--- | :--- | :--- |
| **RQ1 — Hiệu năng tổng thể** | Phương pháp đề xuất có nâng được cận dưới accuracy khi phân phối đổi và giữ accuracy trung bình tốt hơn các thuật toán tĩnh không? | **Bảng 1** + **Hình 1** |
| **RQ2 — Ablation & Tập tín hiệu gọn** | Mỗi module đóng góp bao nhiêu? Trong 16 tín hiệu đâu là tập phủ nhỏ nhất không dư thừa? RAG vượt Ordinary Euclidean thế nào? | **Bảng 2A, 2B, 2C** |
| **RQ3 — Độ nhạy & Thử tải** | Hệ thống nhạy cảm ra sao với hai ngưỡng $\tau, \tau_L$ và khi tần suất đổi phân phối tăng từ tĩnh đến đổi mỗi vòng? | **Hình 2** + **Bảng 3** |
| **RQ4 — Chi phí hệ thống** | Tỷ lệ gọi LLM và thời gian xử lý mỗi vòng tiết kiệm được bao nhiêu so với gọi LLM mọi vòng? | **Bảng 4** |

**Chú thích nhanh ký hiệu ngưỡng trong RQ3:**
- $d_t$ : độ lệch đặc trưng dữ liệu tại vòng $t$ so với vòng neo.
- $\tau$ : nếu $d_t > \tau \Rightarrow$ dữ liệu bị lệch đi.
- $\tau_L$ : nếu mức tăng loss khi chạy forward ngay tại client ở đầu vòng vượt $\tau_L \Rightarrow$ mô hình bị sốc với dữ liệu mới.

---

## 2. Dữ Liệu, Kịch Bản Động & Kho Tri Thức RAG

### 2.1. Ba bộ dữ liệu đánh giá độc lập
Mỗi bộ dữ liệu được **train và đánh giá độc lập từ đầu** bằng cùng phương pháp để chứng minh khả năng tổng quát hóa:
1. **CIFAR-10** : 10 lớp, ảnh màu 32×32 — bộ benchmark chính.
2. **MNIST** : 10 lớp, ảnh xám 28×28 — miền ảnh đơn giản, chạy nhanh.
3. **CIFAR-100** : 100 lớp, ảnh màu 32×32 — thử thách khi số lớp lớn.

### 2.2. Bốn kịch bản thay đổi phân phối
Sử dụng 11 kiểu chia trong `PARTITIONERS` kết hợp các `SeedPolicy`:
- **S1 — Định kỳ / Mốc (`period`, `milestone`):** ổn định 5 vòng rồi đổi kiểu chia.
- **S2 — Biến động dồn dập (`burst`):** 4 vòng ổn định xen kẽ 2 vòng đổi liên tiếp.
- **S3 — Cực đoan (`random`, `every_round`):** đổi phân phối ngẫu nhiên gần như mọi vòng.
- **S4 — Chuyển pha chẩn đoán:** chuỗi `gần IID → Non-IID A → Non-IID B → gần IID` để kiểm tra trực tiếp 2 ca bỏ sót sốc và báo động giả.

### 2.3. Quy tắc đánh giá sạch & Xây dựng kho tri thức RAG
- **Tập test đánh giá:** Sau mỗi vòng, lấy mô hình toàn cục $w_t$ đánh giá trực tiếp trên **tập test chuẩn** của từng bộ dữ liệu — không dùng proxy data và không đưa tập test vào tín hiệu hay prompt.
- **Kho tri thức RAG:** Gồm **11 kiểu chia × 10–20 lần random `data_seed` mỗi kiểu = 110–220 kịch bản**. Với mỗi kịch bản, chạy các thuật toán trong $\mathcal{A}$ đến mốc hội tụ và lưu bảng `mean_acc` trung bình 3–5 vòng cuối của toàn bộ $M$ thuật toán.
- **Chạy thực nghiệm online:** `data_seed` được random hoàn toàn theo `SeedPolicy`. Chuẩn hóa Z-score và ngưỡng $\tau$ chỉ fit trên kho tri thức RAG.

---

## 3. Hệ Thống Baselines 3 Tầng

- **Tầng 1 — Kinh điển & Mốc sàn:**
  - Trong danh sách chọn $\mathcal{A}$ : `FedAvg`, `RandomSelector`.
  - Ngoài danh sách chọn $\mathcal{A}$ : `FedProx`, `MOON`, `SCAFFOLD`.
- **Tầng 2 — Thuật toán FL Non-IID tĩnh tiêu chuẩn trong $\mathcal{A}$:**
  - Đại diện các nhóm T1–T6 : `FedImp`, `FedLA`, `FedA2W`, `FedAWA`, `FedCW`, `ShapFed-WA`.
- **Tầng 3 — Bộ chọn động & Mốc đối chiếu:**
  - `Ordinary Euclidean k-NN + LLM` : baseline truy xuất đơn giản bằng khoảng cách Euclid.
  - `Always-LLM` : gọi LLM ở 100% số vòng — mốc trên về chi phí API.
  - `Static Best-in-Hindsight` : thuật toán tĩnh đạt kết quả tốt nhất sau khi chạy xong — mốc kiểm tra cận dưới.

---

## 4. Chỉ Số Đánh Giá

- **Mean Accuracy** : độ chính xác trung bình qua toàn bộ $T$ vòng.
- **Final Accuracy** : độ chính xác ở vòng cuối cùng $T$.
- **Worst-Case Floor** : $\min_{t \in \mathcal{T}_{\text{drift}}} \text{Acc}(t)$ — đáy accuracy trong các vòng đổi phân phối, càng cao càng tốt.
- **$\text{WorstDrop}_{20\%}$** : độ tụt trung bình ở 20% vòng thua nặng nhất so với thuật toán tĩnh tốt nhất, càng gần 0 càng tốt.
- **LLM Call Rate** : tỷ lệ vòng gọi LLM.
- **Switching Rate** : tỷ lệ vòng đổi thuật toán.
- **Latency / Round** : thời gian trích xuất 16 tín hiệu + truy xuất RAG + gọi LLM mỗi vòng.

---

## 5. Ablation Study

### 5.1. Bảng 2A — Gỡ từng module

| Cấu hình | 15 Data Signals | Signal #16 `pre_loss` | Risk Gate $\tau_L$ | Fallback `FedAvg` | Retriever | Shock Damping |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0 — Baseline cũ** | ✓ | ✗ | ✗ | ✗ | Euclid | ✗ |
| **M1 — + Signal #16** | ✓ | ✓ | ✗ | ✗ | Euclid | ✗ |
| **M2 — + Risk Gate** | ✓ | ✓ | ✓ | ✗ | Euclid | ✗ |
| **M3 — + Fallback** | ✓ | ✓ | ✓ | ✓ | Euclid | ✗ |
| **M4 — + RAG đề xuất** | ✓ | ✓ | ✓ | ✓ | **RAG** | ✗ |
| **M5 — Full** | ✓ | ✓ | ✓ | ✓ | **RAG** | ✓ |
| **M6 — Zero-shot LLM** | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |

**Giải thích từng cột:**
- **15 Data Signals** : 15 tín hiệu mô tả dữ liệu cục bộ tại client trước khi train.
- **Signal #16 `pre_loss`** : loss chạy forward trên mô hình $w_{t-1}$ đầu vòng, nâng tổng đặc trưng lên $16 \times 4 = 64$.
- **Risk Gate $\tau_L$** : cổng có hướng — mở khi loss tăng vượt $\tau_L$ để bắt cú sốc thật, đóng khi dữ liệu dễ đi.
- **Fallback `FedAvg`** : khi dữ liệu về vùng gần IID và không sốc, tự chuyển về `FedAvg` mà không gọi LLM.
- **Retriever** : so sánh Ordinary Euclidean baseline, Standard RAG đề xuất và Zero-shot không dùng kho tri thức.
- **Shock Damping** : trộn giảm chấn $w_t = (1-\eta)w_{t-1} + \eta w_t^{\text{agg}}$ khi sốc và xả bộ nhớ cũ khi đổi thuật toán stateful.

### 5.2. Bảng 2B — Tìm tập phủ tín hiệu nhỏ nhất
1. **Phân tích tương quan Spearman offline:** đo tương quan giữa 16 tín hiệu trên 110–220 kịch bản để phát hiện nhóm suy diễn được từ nhau, ví dụ `S_entropy` ↔ `HD_uniform` ↔ `m_missing_tau5`.
2. **Gỡ theo 5 nhánh lớn:** bỏ lần lượt từng nhánh 1A cỡ mẫu, 1B nhãn, 1C ảnh, 1D nhiễu nhãn kNN, 1E `pre_update_loss`, sau đó tạo bản rút gọn 6–8 tín hiệu ít tương quan nhất để đối chiếu.

### 5.3. Bảng 2C — So sánh Retriever trên nền Ordinary Euclidean

| Retriever | Cơ chế | Lý do thử nghiệm |
| :--- | :--- | :--- |
| **Ordinary Euclidean** | Khoảng cách $L_2$ trên vector 64-D chuẩn hóa Z-score. | Mốc sàn đơn giản nhất, dễ bị kéo lệch khi 1–2 chiều có giá trị lớn bất thường. |
| **Numerical Cosine RAG** | Cosine Similarity trên vector 64-D chuẩn hóa Z-score. | Chỉ so hướng của hồ sơ Non-IID, không bị ảnh hưởng độ lớn biên độ, tốc độ dưới 0.1 ms. |
| **Text-Embedding RAG** | Chuyển 16 tín hiệu thành mô tả văn bản ngắn rồi nhúng bằng encoder chuẩn. | Đúng chuẩn RAG ngôn ngữ tự nhiên, dễ mở rộng thêm ngữ cảnh mô tả về sau. |

---

## 6. Độ Tin Cậy Thống Kê

- Chạy lặp trên **5 random seeds độc lập**, báo cáo toàn bộ bảng dạng $\text{mean} \pm \text{std}$.
- Kiểm định ý nghĩa thống kê bằng **Wilcoxon signed-rank test** với ngưỡng $p < 0.05$ cho hai chỉ số trọng tâm `Worst-Case Floor` và `WorstDrop_20%`.
