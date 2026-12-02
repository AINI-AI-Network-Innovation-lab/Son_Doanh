# Kế Hoạch Thử Nghiệm 12 Kịch Bản & Chẩn Đoán Theo Tín Hiệu (`EXPERIMENT_PLAN.md`)

Kế hoạch thực nghiệm được thiết kế dựa trên **Mục 8** của [final-algorithm.html](./final-algorithm.html) nhằm:
1. Đo hiệu năng dài hạn (Full-Trajectory) của **17 thuật toán** (**12 Chọn + 5 Baseline**) trên **12 kịch bản có kiểm soát (`S1`–`S7` và `M1`–`M5`)**.
2. Đo nhân quả từng vòng giao tiếp $t$ giữa **12 cảm biến tín hiệu ($s_t$)** và độ cải thiện của **14 chiến lược weighting** thông qua thí nghiệm **Same-Starting-Point 1-Round Counterfactual**.
3. Tự động rút ra luật chuyển đổi thuật toán theo vòng (**Dynamic Per-Round Switching**) và trực quan hóa không gian trọng số.

---

## 1. Kiến trúc Module Thực Nghiệm Dự Kiến (`experiments/`)

Sau khi hoàn thiện code 11 thuật toán còn lại trong `algo/`, triển khai thư mục `experiments/` dùng chung hạ tầng `common/`:

```text
experiments/
├── sensors.py            # Bộ 12 cảm biến tín hiệu s_t tại server mỗi vòng t
├── scenarios.py          # Bộ sinh dữ liệu & nhiễu cho 12 kịch bản (S1–S7, M1–M5)
├── counterfactual.py     # Trình chạy Same-Starting-Point 1-Round (2 trục FedAvg & FedAWARE)
├── benchmark.py          # Trình chạy Full-Trajectory (17 thuật toán x 12 kịch bản x 3-5 seeds)
├── analyze_causality.py  # Ma trận Spearman, Decision Tree (depth 3-4) & PCA 2D
└── dynamic_switch.py     # Chạy kiểm chứng khép kín luật Dynamic Per-Round Switching
```

---

## 2. Bộ 12 Cảm Biến Tín Hiệu Tại Vòng $t$ (`s_t`)

Tại mỗi vòng giao tiếp $t$, trước khi tổng hợp, server ghi lại đồng bộ 12 cảm biến từ tập client tham gia $S_t$:

| Không gian | Biến trong `s_t` | Công thức / Ý nghĩa | Ngưỡng cảnh báo chế độ |
| :--- | :--- | :--- | :--- |
| Nhãn | `H_std`, `H_min` | Độ lệch chuẩn & min của Shannon Entropy nhãn | `H_std` cao $\to$ phân hóa mạnh; `H_min ≈ 0` $\to$ có client 1 lớp |
| Nhãn | `R_rare_max` | $\max_{i,j} S(c_i, l_j) / S(l_j)$ | $\approx 1$ kèm `H_min ≈ 0` $\to$ lớp hiếm cô lập (`FedLA`) |
| Cỡ mẫu | `N_gini` | Hệ số Gini của $\{n_i\}$ | $> 0.4$ $\to$ Quantity Skew mạnh |
| Loss nội bộ | `L2_var_ratio` | $\max \mathbb{V}[L^2] / \text{median} \mathbb{V}[L^2]$ | $> 3\times$ $\to$ Nhiễu nhãn (`FedGBE`) |
| Loss liên client | `Loss_skew_sk`, `Loss_left_tail` | Skewness $sk$ & $(\text{median}(L)-\min(L))/\text{IQR}(L)$ | Đuôi trái tụt sâu ($\min(L)\approx 0$) $\to$ Overfit (`FedA2W`) |
| Trước SGD | `G_pre_cv` | Hệ số biến thiên chuẩn gradient trước SGD | Cao $\to$ mức khớp global–local chênh mạnh (`FedAAW`) |
| Độ dời | `Mag_cv` | Hệ số biến thiên $\|\Delta w_i^t\|_2$ | Cao $\to$ lệch local epochs / phóng đại (`FedMGDA+`, `ShapFed-WA`) |
| Độ dời | `G_conflict_rate` | Tỷ lệ cặp $\cos(\Delta w_i^t, \Delta w_j^t) < 0$ | $> 0.3$ $\to$ Gradient Conflict (`FedMGDA+`) |
| Độ dời | `LUD_t` | $\sqrt{\sum p_i \|\Delta w_i\|^2 / \|\sum p_i \Delta w_i\|^2}$ | Cao ở pha giữa–cuối $\to$ cập nhật phân tán (`FedAWARE`, `FedAWA`) |
| Đám mây | `Cloud_outlier_l1` | Tỷ lệ khoảng cách $L_1$ max / median tới tâm $\bar{w}^t$ | Cao đột biến $\to$ Outlier / Feature Shift (`RegSimAgg`, tránh `FedCW`) |
| Đám mây | `Dist_l2_cv`, `round_ratio` | CV của $\|w - w_k\|_2$ & $t / T$ | `round_ratio` nhỏ + sạch nhiễu $\to$ khám phá (`FedCW`) |
| Lớp cuối | `Head_vs_Backbone` | Độ phân tán cosine `fc.weight` / độ phân tán $L_1$ backbone | Cao $\to$ lệch nhãn (`ShapFed-WA`); Thấp $\to$ lệch đặc trưng (`RegSimAgg`) |

---

## 3. Ma Trận 12 Kịch Bản Thực Nghiệm (`S1`–`S7` & `M1`–`M5`)

### Nhóm A — 7 Kịch bản từ Không gian Dữ liệu (`S1`–`S7`)

| Mã | Tên kịch bản | Thiết lập đầu vào có kiểm soát | Kỳ vọng thắng | Dự kiến dễ thất bại |
| :--- | :--- | :--- | :--- | :--- |
| **S1** | Kiểm soát IID | CIFAR-10 / EMNIST, Dirichlet $\alpha = 100$ | `FedAvg`, `FedAWARE`, `FedAAW`, `FedAWA`, `FedDisco` | `FedMGDA+` (nếu $\epsilon=1$) |
| **S2** | Quét Dirichlet | Quét $\alpha \in \{0.5, 0.1, 0.05\}$, $K=100, k_r=0.1$ | `FedAWARE`, `FedAAW`, `FedAWA`, `FedDisco`, `FedImp` | `FedAvg`, `FedAdp` |
| **S3** | Lệch đa số đồng đều | 70% client cùng chỉ giữ đúng 2 lớp giống hệt nhau + 30% cân bằng | `FedImp`, `FedDisco`, `FedAAW` | `FedAdp` (bị đám đông lệch kéo sụp) |
| **S4** | Cô lập lớp hiếm | 10% client giữ độc quyền 2 lớp hiếm ($S_i = 0$), $k_r = 0.1$ | `FedLA`, `ShapFed-WA`, `FedMGDA+` | `FedImp` ($\tau$ nhỏ), `FedDisco` ($a$ lớn) |
| **S5** | Lệch số lượng & nhãn | Cỡ mẫu phân phối power-law ($30\times$); client lớn nhất lệch nhãn mạnh nhất | `FedDisco`, `FedImp`, `FedAAW`, `FedLA` | `FedAvg` (bị client lớn áp đảo) |
| **S6** | Lệch đặc trưng thuần | Nhãn IID giống nhau, biến đổi góc xoay / độ mờ / độ tương phản ảnh giữa các client | `RegSimAgg`, `FedAWARE`, `FedAWA`, `FedMGDA+` | Toàn bộ nhóm `T1` suy biến thành `FedAvg` |
| **S7** | Non-IID + Nhiễu nhãn | Dirichlet $\alpha = 0.3$ + đảo nhãn ngẫu nhiên 20%–40% trên 40% số client | `FedGBE`, `FedA2W`, `FedMGDA+` | Toàn bộ nhóm `T1` (mù trước nhiễu nhãn) |

### Nhóm B — 5 Kịch bản từ Không gian Mô hình & Loss (`M1`–`M5`)

| Mã | Tên kịch bản | Thiết lập nhiễu / bất đối xứng | Kỳ vọng thắng | Dự kiến dễ thất bại |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | Lệch biên độ cập nhật | Khác local epochs $E \in \{1, 8\}$ hoặc phóng đại $\Delta w_i$ lên $5\times$ | `FedMGDA+`, `ShapFed-WA` | `FedAvg`, `FedAWARE` (không chuẩn hóa độ dài) |
| **M2** | Điểm bay lạc đám mây | 20% client drift nặng (local `lr` gấp $5\times$ hoặc nhiễu tham số) | `RegSimAgg`, `FedAWA`, `FedAWARE` | `FedCW` ($\beta > 0$ thưởng nhầm outlier), nhóm `T1` |
| **M3** | Hai cụm bất đối xứng | 2 cụm cập nhật góc tù ($> 90^\circ$), quy mô 70% vs. 30% | `FedMGDA+`, `FedAWARE` | Nhóm theo đám đông (`FedAWA`, `RegSimAgg`, `FedAdp`) |
| **M4** | Rung lắc thời gian cao | Tham gia thấp $k_r = 0.05$ + `lr` lớn làm tâm đám mây rung lắc mạnh | Nhóm Stateful (`FedAWARE`, `FedAAW`, `RegSimAgg`) | Nhóm Stateless chỉ nhìn 1 vòng |
| **M5** | Quá khớp đuôi trái | 20% client chỉ có 30–50 mẫu thuộc 1 lớp chạy $E = 10$ ($\text{loss}\approx 0, \text{var}\approx 0$) | `FedA2W`, `FedDisco`, `FedImp` | `FedGBE` (dễ thưởng nhầm client overfit) |

---

## 4. Quy Trình Thực Nghiệm 4 Bước (Theo Mục 8.3)

### Bước 1 — Thí nghiệm Same-Starting-Point 1-Round Counterfactual
- **Mục đích:** Đo hiệu quả thuần của phép gán trọng số ở từng vòng $t$ trên cùng xuất phát điểm, không tốn thêm chi phí train client.
- **Cách chạy:**
  1. Chạy 2 quỹ đạo trục nền độc lập từ $t = 1 \dots T$: **`FedAvg` backbone** và **`FedAWARE` backbone** (tránh thiên vị quỹ đạo).
  2. Tại mỗi vòng $t$, từ cùng đám mây $\{w_i^t\}$ vừa train xong, ghi vector 12 cảm biến `s_t` và áp dụng song song **14 chiến lược weighting** (12 Thuật toán Chọn + `FedAvg` + `FedAdp`).
  3. Chạy inference đo bước nhảy 1 vòng cho từng chiến lược $m$:
     - $\Delta \text{Acc}_m(t)$ (Global Test Accuracy)
     - $\Delta \text{Loss}_m(t)$ (Global Test Loss)
     - $\Delta \text{Worst10\%}_m(t)$ (Độ công bằng trên 10% client/nhóm tệ nhất)
     - $\Delta \text{RareRecall}_m(t)$ (Recall trên các lớp hiếm ở `S4`)

### Bước 2 — Thí nghiệm Full-Trajectory Benchmark (17 Thuật toán $\times$ 12 Kịch bản)
- Chạy đầy đủ **17 thuật toán** (14 weighting + `FedProx`, `SCAFFOLD`, `MOON`) qua $T$ vòng trên từng kịch bản với **3–5 random seeds**.
- **Cấu hình bắt buộc khi benchmark:**
  - `FedDisco`: set `moon-mu = 0.0` để đo thuần túy weighting `FedDisco` (và có thể tách thêm dòng `FedDisco+MOON` nếu so sánh biến thể lai).
  - `FedAdp`: sử dụng bộ đếm số vòng client thực sự tham gia $c_i$ (đã vá trong `algo/Baseline/FedAdp/source/strategy.py`).
- Chỉ số báo cáo: Final Test Accuracy ($\text{mean} \pm \text{std}$), Round-to-Target-Accuracy, Worst-10% Client Accuracy, và Rare-Class Recall.

### Bước 3 — Phân tích Nhân quả Tín hiệu & Huấn luyện Decision Tree
- Tính **ma trận nhiệt tương quan hạng Spearman** giữa 12 cảm biến `s_t` và $\Delta \text{Acc}_m(t) / \Delta \text{Loss}_m(t)$ của 14 thuật toán weighting $\to$ kiểm chứng sở trường và điểm mù thực nghiệm.
- Huấn luyện **Decision Tree (độ sâu 3–4)**: đầu vào `(s_t, round_ratio)`, nhãn là thuật toán có bước nhảy tốt nhất tại vòng $t$ để rút ra bộ luật chuyển đổi IF–THEN định lượng:
  - `L2_var_ratio` cao $\to$ `FedGBE`
  - `Loss_left_tail` cao & `Loss_skew_sk` lệch mạnh $\to$ `FedA2W`
  - `G_conflict_rate` cao hoặc `Mag_cv` cao $\to$ `FedMGDA+`
  - `Cloud_outlier_l1` cao hoặc (`H_std` thấp & `Head_vs_Backbone` thấp) $\to$ `RegSimAgg`
  - `R_rare_max ≈ 1` & `H_min ≈ 0` $\to$ `FedLA` (hoặc `ShapFed-WA` nếu không chia sẻ nhãn)
  - Pha đầu dữ liệu sạch $\to$ `FedCW` ($\beta > 0$) / `FedImp` / `FedDisco`
  - Pha giữa–cuối Non-IID nặng + Partial Participation $\to$ `FedAWARE` / `FedAAW` / `FedAWA`

### Bước 4 — Kiểm chứng Khép kín & Trực quan hóa PCA 2D
- Tạo **kịch bản hỗn hợp (Mixed Regime)** thay đổi trạng thái theo pha (ví dụ: pha đầu sạch $\to$ pha giữa có nhiễu nhãn/outlier $\to$ pha cuối xung đột/partial participation).
- So sánh **Dynamic Per-Round Switching** (chọn strategy theo luật cây quyết định từng vòng) với từng thuật toán đơn lẻ chạy cố định.
- Vẽ **PCA 2D đám mây mô hình cục bộ $\{w_i^t\}$** (kích thước điểm = trọng số gán $p_i^t$, màu = vai trò client: sạch / nhiễu nhãn / overfit / lớp hiếm / outlier) để trực quan hóa bằng chứng.

---

## 5. Lịch Thực Thi Gợi Ý

1. **Tuần 1:** Hoàn tất code `T1` (`FedImp`, `FedLA`) + `T2` (`FedGBE`, `FedA2W`) và chạy smoke test từng app.
2. **Tuần 2:** Hoàn tất code `T5` (`RegSimAgg`, `FedCW`), `T6` (`ShapFed-WA`), `T3` (`FedAAW`), `T4` (`FedAWARE`, `FedAWA`, `FedMGDA+`).
3. **Tuần 3:** Xây dựng `experiments/sensors.py` + `experiments/scenarios.py` (12 kịch bản `S1`–`S7`, `M1`–`M5`) và kiểm chứng 12 cảm biến `s_t` lên đúng dấu hiệu ở mỗi kịch bản.
4. **Tuần 4:** Chạy thí nghiệm `Same-Starting-Point` + `Full-Trajectory` (3–5 seeds), tính tương quan Spearman, huấn luyện Decision Tree, chạy kiểm chứng Dynamic Switching & xuất biểu đồ PCA 2D.
