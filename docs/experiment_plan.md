# Kế hoạch thử nghiệm kịch bản và tương quan dữ liệu - tín hiệu

Tài liệu này mô tả thiết kế thực nghiệm dự kiến nhằm:
1. Đo quan hệ giữa chế độ dữ liệu/mô hình đầu vào, vector tín hiệu quan sát tại server mỗi vòng `t`, và độ cải thiện của từng thuật toán gộp trọng số.
2. Kiểm chứng hiệu năng dài hạn của 17 thuật toán (12 thuật toán chọn + 5 baseline) trên 12 kịch bản có kiểm soát.
3. Rút ra bộ luật chuyển đổi thuật toán theo từng vòng giao tiếp (Dynamic Per-Round Switching).

---

## 1. Cấu trúc module thực nghiệm dự kiến (`experiments/`)

```text
experiments/
├── run_2tbedu15m_cifar10.py       # Runner benchmark hiện có cho nhóm thuật toán đã cài đặt
├── colab_2tbedu15m_cifar10.ipynb  # Notebook chạy benchmark trên GPU Colab
├── sensors.py                     # Tính 12 cảm biến tín hiệu s_t tại server trước khi gộp
├── scenarios.py                   # Sinh phân hoạch dữ liệu và nhiễu cho 12 kịch bản (S1-S7, M1-M5)
├── counterfactual.py              # Đo bước nhảy 1 vòng từ cùng xuất phát điểm (Same-Starting-Point)
├── benchmark.py                   # Chạy hết quỹ đạo T vòng trên 12 kịch bản (3-5 seeds)
├── analyze_causality.py           # Tính tương quan hạng Spearman, huấn luyện Decision Tree và vẽ PCA 2D
└── dynamic_switch.py              # Kiểm chứng cơ chế chọn thuật toán động theo vòng
```

---

## 2. Bộ 12 cảm biến tín hiệu tại server (`s_t`)

Ở mỗi vòng `t`, trước bước gộp mô hình, server thu thập vector tín hiệu `s_t` từ tập client tham gia `S_t`:

| Không gian tín hiệu | Biến trong `s_t` | Định nghĩa | Dấu hiệu nhận diện chế độ |
| :--- | :--- | :--- | :--- |
| Phân phối nhãn | `H_std`, `H_min` | Độ lệch chuẩn và giá trị nhỏ nhất của entropy nhãn Shannon giữa các client | `H_std` cao báo hiệu lệch nhãn không đều; `H_min ~ 0` báo hiệu có client chỉ giữ 1 lớp |
| Phân phối nhãn | `R_rare_max` | Tỷ lệ mẫu lớp hiếm lớn nhất tập trung tại một client `max_{i,j} S(c_i, l_j) / S(l_j)` | Xấp xỉ `1.0` đi kèm `H_min ~ 0` báo hiệu lớp hiếm bị cô lập (`FedLA`) |
| Cỡ mẫu | `N_gini` | Hệ số Gini của số mẫu `{n_i}` | `> 0.4` báo hiệu lệch số lượng mẫu mạnh (Quantity Skew) |
| Loss nội bộ | `L2_var_ratio` | Tỷ số `max Var[L^2] / median Var[L^2]` giữa các batch trên từng client | `> 3x` báo hiệu nhiễu nhãn cục bộ (`FedGBE`) |
| Loss liên client | `Loss_skew_sk`, `Loss_left_tail` | Độ lệch `sk` và khoảng cách đuôi trái `(median(L) - min(L)) / IQR(L)` | Đuôi trái kéo dài (`min(L) ~ 0`) báo hiệu client ít mẫu bị overfit (`FedA2W`) |
| Gradient trước SGD | `G_pre_cv` | Hệ số biến thiên chuẩn gradient toàn cục tính trên tập cục bộ trước khi train | Giá trị cao báo hiệu độ lệch khớp global-local lớn (`FedAAW`) |
| Độ dời cập nhật | `Mag_cv` | Hệ số biến thiên của chuẩn độ dời `||Delta w_i^t||_2` | Giá trị cao báo hiệu lệch số bước SGD hoặc phóng đại cập nhật (`FedMGDA+`, `ShapFed-WA`) |
| Độ dời cập nhật | `G_conflict_rate` | Tỷ lệ cặp client có `cos(Delta w_i^t, Delta w_j^t) < 0` | `> 0.3` báo hiệu xung đột hướng cập nhật (`FedMGDA+`) |
| Độ dời cập nhật | `LUD_t` | Tỷ số phân tán độ dời cục bộ so với vector gộp | Cao ở pha giữa và cuối báo hiệu client vẫn kéo ngược nhau (`FedAWARE`, `FedAWA`) |
| Đám mây tham số | `Cloud_outlier_l1` | Tỷ số khoảng cách `L1` lớn nhất chia cho trung vị tới tâm đám mây | Tăng vọt khi xuất hiện outlier tham số hoặc lệch đặc trưng (`RegSimAgg`, tránh `FedCW`) |
| Đám mây tham số | `Dist_l2_cv`, `round_ratio` | Hệ số biến thiên khoảng cách `L2` tới mô hình toàn cục và tỷ lệ vòng `t / T` | `round_ratio` nhỏ và không có outlier phù hợp cho khám phá biên đám mây (`FedCW`) |
| Lớp phân loại cuối | `Head_vs_Backbone` | Tỷ số độ phân tán cosine ở `fc.weight` chia cho độ phân tán `L1` ở backbone | Cao khi lệch nhãn thuần (`ShapFed-WA`); thấp khi lệch đặc trưng đầu vào (`RegSimAgg`) |

---

## 3. Ma trận 12 kịch bản kiểm soát (`S1`-`S7` và `M1`-`M5`)

### 3.1. Nhóm kịch bản từ không gian dữ liệu (`S1`-`S7`)

| Mã | Kịch bản | Thiết lập dữ liệu đầu vào | Nhóm dự kiến phù hợp | Nhóm dự kiến suy giảm |
| :--- | :--- | :--- | :--- | :--- |
| `S1` | Đối chứng IID | CIFAR-10 / EMNIST, Dirichlet `alpha = 100` | `FedAvg`, `FedAWARE`, `FedAAW`, `FedAWA`, `FedDisco` | `FedMGDA+` khi ràng buộc quá lỏng |
| `S2` | Quét mức lệch nhãn | Dirichlet `alpha in {0.5, 0.1, 0.05}`, `K = 100`, tỷ lệ tham gia `k_r = 0.1` | `FedAWARE`, `FedAAW`, `FedAWA`, `FedDisco`, `FedImp` | `FedAvg`, `FedAdp` |
| `S3` | Đám đông lệch giống nhau | 70% client chỉ giữ cùng 2 lớp, 30% client còn lại cân bằng | `FedImp`, `FedDisco`, `FedAAW` | `FedAdp` (bị nhóm 70% kéo lệch tâm) |
| `S4` | Cô lập lớp hiếm | 10% client giữ độc quyền 2 lớp hiếm (`S_i = 0`), `k_r = 0.1` | `FedLA`, `ShapFed-WA` | `FedImp` (`tau` nhỏ), `FedDisco` (`a` lớn) |
| `S5` | Lệch kép số lượng và nhãn | Cỡ mẫu phân phối lũy thừa chênh 30 lần; client nhiều mẫu nhất lệch nhãn mạnh nhất | `FedDisco`, `FedImp`, `FedAAW`, `FedLA` | `FedAvg` |
| `S6` | Lệch đặc trưng thuần | Phân phối nhãn IID như nhau nhưng khác góc xoay, độ mờ hoặc tương phản ảnh | `RegSimAgg`, `FedAWARE`, `FedAWA`, `FedMGDA+` | Nhóm `T1` (trọng số suy biến về `FedAvg`) |
| `S7` | Non-IID kèm nhiễu nhãn | Dirichlet `alpha = 0.3`, lật nhãn ngẫu nhiên 20%-40% trên 40% số client | `FedGBE`, `FedA2W` | Nhóm `T1` (không đọc tín hiệu loss) |

### 3.2. Nhóm kịch bản từ không gian mô hình và hàm mất mát (`M1`-`M5`)

| Mã | Kịch bản | Thiết lập bất đối xứng huấn luyện | Nhóm dự kiến phù hợp | Nhóm dự kiến suy giảm |
| :--- | :--- | :--- | :--- | :--- |
| `M1` | Lệch biên độ cập nhật | Khác số epoch cục bộ `E in {1, 8}` hoặc nhân biên độ `Delta w_i` lên `5x` | `ShapFed-WA`, `FedMGDA+` (trên mạng không dùng BatchNorm hoặc đã căn chuẩn bước nhảy) | `FedAvg`, `FedAWARE` (chưa chuẩn hóa độ dài vector) |
| `M2` | Outlier tham số | 20% client dùng `lr` gấp `5x` hoặc cộng nhiễu trực tiếp vào trọng số | `RegSimAgg`, `FedAWA` | `FedCW` (`beta > 0` thưởng nhầm mô hình bay xa), nhóm `T1` |
| `M3` | Hai cụm đối hướng | Hai cụm cập nhật tạo góc tù `> 90` độ với tỷ lệ 70% và 30% | `FedMGDA+`, `FedAWARE` | Các thuật toán lấy theo hướng số đông (`FedAdp`, `FedAWA`) |
| `M4` | Dao động theo thời gian | Tham gia thấp `k_r = 0.05` kết hợp `lr` đầu pha lớn | Nhóm có bộ nhớ qua vòng (`FedAAW`, `FedAWARE`, `RegSimAgg`) | Nhóm chỉ tính trọng số rời rạc từng vòng |
| `M5` | Quá khớp đuôi trái | 20% client chỉ có 30-50 mẫu của 1 lớp nhưng train `E = 10` (`loss ~ 0`, `var ~ 0`) | `FedA2W`, `FedLA` | `FedGBE` (dễ chấm nhầm client overfit là dữ liệu sạch) |

---

## 4. Quy trình đo và phân tích tương quan

### Bước 1 - Đo nhân quả 1 vòng từ cùng xuất phát điểm (Same-Starting-Point Counterfactual)
- Chạy 2 quỹ đạo nền độc lập qua `T` vòng (ví dụ `FedAvg` và `FedAAW` / `FedAWARE`) để tránh lệch về một quỹ đạo duy nhất.
- Tại mỗi vòng `t`, giữ nguyên đám mây mô hình cục bộ `{w_i^t}` vừa huấn luyện xong, ghi lại vector 12 tín hiệu `s_t`, rồi áp dụng song song 14 công thức gộp trọng số.
- Đánh giá trực tiếp mô hình sau gộp của từng công thức `m` trên tập test để thu độ chênh lệch 1 vòng:
  - `Delta Acc_m(t)`: mức tăng độ chính xác toàn cục.
  - `Delta Loss_m(t)`: mức giảm test loss toàn cục.
  - `Delta Worst10%_m(t)`: mức cải thiện trên 10% lớp hoặc client kém nhất.
  - `Delta RareRecall_m(t)`: recall của các lớp hiếm trong kịch bản `S4`.

### Bước 2 - Chạy hết quỹ đạo (Full-Trajectory Benchmark)
- Chạy trọn vẹn `T` vòng cho 17 thuật toán trên 12 kịch bản, lặp lại với `3-5` random seeds.
- Khi đo riêng hiệu ứng gán trọng số của `FedDisco`, đặt `moon-mu = 0.0` để tách khỏi contrastive loss ở client.
- Ghi nhận `final_test_acc`, `best_test_acc`, số vòng chạm ngưỡng accuracy mục tiêu, và độ lệch chuẩn giữa các seed.

### Bước 3 - Tính tương quan dữ liệu - tín hiệu và rút luật chọn thuật toán
- Lập ma trận tương quan hạng Spearman giữa từng biến trong `s_t` và `Delta Acc_m(t)` / `Delta Loss_m(t)` của mỗi thuật toán. Ma trận này cho biết tín hiệu nào dự báo đúng thời điểm một thuật toán vượt hoặc thua `FedAvg`.
- Huấn luyện cây quyết định nông (Decision Tree độ sâu `3-4`) nhận đầu vào `(s_t, round_ratio)` và dự đoán thuật toán cho `Delta Acc_m(t)` cao nhất ở vòng đó.

### Bước 4 - Kiểm chứng chuyển đổi động theo vòng
- Thiết kế kịch bản pha trộn thay đổi chế độ theo thời gian (ví dụ: pha đầu dữ liệu sạch lệch nhãn, pha giữa xuất hiện nhiễu nhãn hoặc outlier, pha cuối giảm tỷ lệ client tham gia).
- So sánh bộ điều phối chọn thuật toán theo cây quyết định ở từng vòng với từng thuật toán cố định chạy từ đầu đến cuối, kèm hình chiếu PCA 2D của đám mây tham số và trọng số gán `p_i^t`.
