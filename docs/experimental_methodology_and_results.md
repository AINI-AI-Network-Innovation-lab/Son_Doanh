# Phương pháp thực nghiệm và kết quả tổng hợp 550 mẫu trên 12 thuật toán Học liên kết

Phạm vi hiện tại hoàn tất thực nghiệm hội tụ 12 thuật toán (`T1` đến `T6`), trích xuất 15 tín hiệu dữ liệu cục bộ riêng tư tại $t = 0$, hợp nhất bộ dữ liệu chuẩn trong `results/` và chốt phương án đo khoảng cách tìm mẫu tương đồng, dừng trước bước ghép prompt cho LLM.

## 1. Lưới thực nghiệm 550 kịch bản Non-IID trên CIFAR-10

Thực nghiệm lấy tích Đề-các giữa `11` hàm chia chỉ số mẫu (`PARTITION_LIST` trong `common/dynamic_data/partitioners.py`) và `5` phép biến đổi cục bộ sau chia (`TRANSFORM_LIST` trong `common/dynamic_data/transforms.py`), tạo ra `55` tổ hợp (`combo_id` từ `0` đến `54`, gom theo từng phép biến đổi thành `5` phiên `session_id` từ `1` đến `5`). Mỗi tổ hợp chạy độc lập trên `10` hạt giống cố định `DEFAULT_10_SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`, tổng cộng **`550` mẫu** (`sample_key = "{partition_name}__{transform_name}__seed{seed}"`).

Tập huấn luyện CIFAR-10 (`50,000` ảnh RGB `32x32`, `C = 10` lớp) được chia rời nhau cho `K = 10` client (`cid` từ `0` đến `9`). Tại mỗi client, chỉ số mẫu được xáo trộn bằng hạt giống `seed + cid * 17` rồi tách cố định `80%` làm `trainloader` và `20%` làm `valloader`. Phép biến đổi cục bộ áp đồng nhất lên cả train và val của client trước bước chuẩn hóa `CIFAR10_STD_NORM`. Biểu đồ phân bố và ảnh mẫu lưu tại `results/partition_visuals/`.

### 1.1. Mười một phương pháp chia dữ liệu (`PARTITION_LIST`)
1. `balanced_iid`: Chia đều ngẫu nhiên cho 10 client (`~4,000` mẫu train, `~1,000` mẫu val mỗi máy, đủ 10 lớp cân bằng).
2. `inner_dirichlet`: Cố định cỡ mẫu ngang nhau giữa 10 client, lấy tỷ lệ lớp nội bộ từng máy theo $\text{Dir}_{10}(\alpha = 0.3)$.
3. `classwise_dirichlet`: Chia từng lớp độc lập xuống 10 client theo $\text{Dir}_{10}(\alpha = 0.25)$, gây lệch đồng thời cả nhãn lẫn cỡ mẫu.
4. `pathological_k2`: Mỗi client chỉ giữ đúng `2 / 10` lớp xoay vòng `(k, k+1) mod 10`.
5. `majority_skew`: `70%` số client (`cid 0..6`) dồn chung vào 2 lớp đa số; `30%` còn lại (`cid 7..9`) giữ đủ 10 lớp cân bằng.
6. `rare_class_isolated`: `20%` số client (`cid 0..1`) giữ độc quyền 2 lớp hiếm (`~1,000` mẫu train/máy); `80%` còn lại chia đều 8 lớp phổ biến.
7. `log_normal_quantity`: Nhãn trong từng máy cân bằng theo IID nhưng cỡ mẫu giữa các máy lệch theo Log-Normal ($\sigma = 0.85$).
8. `coupled_qty_label`: Cỡ mẫu theo luật lũy thừa nghịch đảo, máy càng nhiều mẫu có $\alpha$ Dirichlet càng nhỏ ($\alpha \in [0.08, 2.0]$).
9. `fds_embedding`: Gom `K-Means` 6 cụm trên đặc trưng màu và bố cục ảnh rồi chia $\text{Dir}(\alpha = 0.2)$ các cụm về client để tạo lệch miền ảnh tự nhiên.
10. `dirichlet_sinkhorn`: Khởi tạo ma trận $\text{Dir}(\alpha = 0.2)$ rồi chiếu lặp Sinkhorn-Knopp hai chiều để khóa cỡ mẫu 10 máy bằng nhau tuyệt đối.
11. `left_tail_overfit`: Từ nền `inner_dirichlet`, cắt `20%` số client đầu (`cid 0..1`) xuống còn `40` mẫu gốc (`32` train, `8` val) thuộc duy nhất 1 lớp.

### 1.2. Năm phép biến đổi hậu phân hoạch (`TRANSFORM_LIST`)
1. `identity`: Giữ nguyên điểm ảnh `[0, 1]` và nhãn gốc.
2. `gaussian_noise_graded`: Cộng nhiễu Gaussian tăng bậc thang theo chỉ số máy $\sigma_k = 0.16 \cdot \frac{k + 1}{K}$, cắt biên về `[0, 1]`.
3. `rotation_clusters`: Xoay ảnh theo 4 cụm góc `0°, 90°, 180°, 270°` ứng với `cid % 4`.
4. `brightness_contrast_shift`: Dịch độ sáng trong `[-0.125, +0.125]` và tương phản trong `[0.75, 1.25]` theo chỉ số máy, cắt biên về `[0, 1]`.
5. `heterogeneous_label_noise`: Lật ngẫu nhiên `30%` nhãn trên `40%` số client đầu (`cid 0..3`); `60%` máy còn lại giữ nhãn sạch.

## 2. Huấn luyện hội tụ 12 thuật toán tổng hợp (`T1` đến `T6`)

Trên từng mẫu, cả 12 thuật toán xuất phát từ cùng trọng số khởi tạo $w_0$ và cùng tập dữ liệu cục bộ trên 10 client:

| ID | Thuật toán | Nhóm | Cơ chế tính trọng số gộp mô hình |
| :-: | :--- | :---: | :--- |
| `1` | `FedDisco` | `T1` | Client gửi cỡ mẫu $n_k$ và độ lệch nhãn $L_1$ $d_k$ (`moon_mu = 0.0` để đo thuần phép gộp server). |
| `2` | `FedImp` | `T1` | Client gửi $n_k$ và entropy Shannon chuẩn hóa $S_k$; server gộp theo $n_k \exp(S_k / \tau)$. |
| `3` | `FedLA` | `T1` | Client gửi vector đếm lớp $s_k$; server tính tổng tỷ phần đóng góp lớp $W(c_k)$. |
| `4` | `FedGBE` | `T2` | Client đo bất đồng cận Hellinger-JSD $\eta_k$ đầu vòng; server gộp theo $1 / (\eta_k + \epsilon)$. |
| `5` | `FedA2W` | `T2` | Client gửi `train_loss` cuối vòng $l_k$; server chọn neo Mean/Median theo skewness và phạt mũ hai đầu. |
| `6` | `FedAAW` | `T3` | Client đo bình phương chuẩn gradient toàn tập trước SGD $\|\nabla F_k\|_2^2$; server tích lũy $R_k^t$ và lấy Softmax. |
| `7` | `FedAWARE` | `T4` | Client chạy SGD thuần; server cập nhật động lượng độ dời và giải Frank-Wolfe chuẩn nhỏ nhất. |
| `8` | `FedAWA` | `T4` | Client chạy SGD thuần; server chạy 20 bước Adam kèm điều chuẩn cosine trên khoảng cách vector cập nhật. |
| `9` | `FedMGDA+` | `T4` | Client chạy SGD thuần; server chuẩn hóa đơn vị pseudo-gradient và giải tối ưu Pareto bằng SLSQP. |
| `10` | `RegSimAgg` | `T5` | Client chạy SGD thuần; server lọc cửa sổ trượt và gộp theo nghịch đảo khoảng cách $L_1$ tới tâm đám mây tham số. |
| `11` | `FedCW` | `T5` | Client chạy SGD thuần; Vòng 1 gộp đều, từ Vòng 2 chọn nhóm phân kỳ $L_2$ lớn và gộp trọng số mũ. |
| `12` | `ShapFed-WA` | `T6` | Client chạy SGD thuần; server đo cosine từng hàng tầng phân loại cuối, làm mượt EMA theo điểm Shapley. |

Mạng dùng chung là `ResNet20` (`~0.27M` tham số, `common/models.py`). Mỗi vòng có `10 / 10` client tham gia (`fraction_train = 1.0`, riêng `RegSimAgg` lọc theo cửa sổ trượt gốc), huấn luyện SGD `local_epochs = 3`, `batch_size = 256`, `momentum = 0.9`, `weight_decay = 5e-4`, lịch tốc độ học cosine từ `base_lr = 0.05` về `min_lr = 0.001` trên `max_rounds = 30`. Cuối mỗi vòng, mô hình toàn cục được đo trên `valloader` của từng client để lấy `client_accs` và trung bình không trọng số `mean_acc`. Thuật toán dừng sớm với `patience = 5` (ngưỡng cải thiện `10^-6`) và ghi nhận đỉnh `mean_acc` tại `best_round`.

Hai pha chạy GPU (A100, L4 và RTX PRO 6000 Blackwell G4) được khóa khớp hạt giống: Pha 1 (`experiments/run_prep_phase.py` xuất `results/raw_runs/t123_sessions/session_1..5.jsonl`) chạy Vòng 1 một lần rồi rẽ nhánh hội tụ cho `1..6` (`T1..T3`); Pha 2 (`experiments/run_t456_phase.py` xuất `results/raw_runs/all12_550.jsonl`) nạp lại đúng `seed` gốc, tái tạo cùng $w_0$, cùng `trainloader`/`valloader` và hạt giống SGD Vòng 1 `seed * 1000 + cid` để chạy tiếp `7..12` (`T4..T6`). Hệ thống nạp sẵn dữ liệu lên VRAM qua `FastTensorLoader`, bật AMP (`bfloat16` trên `sm_80+`, `float16` trên `sm_75`), chia sẻ nhân SM đa tiến trình qua `NVIDIA CUDA MPS` và lưu checkpoint hai tầng (`.pt` và `.algos.json`).

## 3. Bộ 15 tín hiệu dữ liệu cục bộ riêng tư tại $t = 0$

Kiểm toán ma trận Vòng 1 cũ `Y = [Y1..Y6]` trên 550 mẫu (chi tiết tại [docs/bao_cao_tin_hieu_rieng_tu_llm.md](./bao_cao_tin_hieu_rieng_tu_llm.md)) cho thấy `client_label_counts` và `Y3` làm lộ `587` ô đơn lẻ ($n_{k,c} = 1$) cùng `1,424` ô hiện diện hiếm ($1 \le n_{k,c} \le 4$); `Y4` và `Y6` ở Vòng 1 bị nhiễu khởi tạo $w_0$ chi phối (`64.04%` phương sai của `Y4` đến từ hạt giống $w_0$); và cả 6 hàng `Y1..Y6` đều mù trước 4 phép biến đổi miền ảnh ($F_{\text{4-img}} \le 0.0821$).

Mô-đun `llm_selector/client_signals.py` và `experiments/extract_client_signals_550.py` thay thế `Y` bằng ma trận **15 tín hiệu `data_signals` kích thước `[15 x 10]`** trích ngay tại $t = 0$ trước khi huấn luyện mạng (chạy trọn 550 mẫu trên GPU G4 trong ~20 giây, lưu vào `results/client_signals_550.jsonl`):
- Nhánh `1A` (quy mô mẫu hiệu dụng & trùng lặp, không dùng nhãn): `log_n_eff`, `r_dup` (băm cảm nhận `MeanHash` `8x8`, độ nhạy $\Delta_1(n_{\text{eff}}) \le 2$).
- Nhánh `1B` (phân phối nhãn bất biến hoán vị & tương quan liên máy ẩn danh): `S_entropy`, `HD_uniform`, `m_missing_tau5` (ẩn ca hiếm $n_{k,c} < 5$), `log_IR_capped`, `label_peer_align` (góc trung bình trên phép chiếu trực giao ngẫu nhiên Haar $\tilde{q}_k = Q(q_k - u)$ dùng khóa riêng giữa các máy, $\Delta_2 = \sqrt{2}/n_k$).
- Nhánh `1C` (vật lý và hình học miền ảnh $P_k(X)$, không dùng nhãn): `mu_luminance`, `sigma_contrast`, `r_clip_sat`, `r_hf_noise`, `edge_anisotropy` (đảo dấu khi xoay `90°/270°`), `vendi_diversity` (đa dạng phổ Vendi trên 20 đặc trưng không gian-màu), `feat_mmd_peer` (khoảng cách MMD từ phác thảo `2x2`-quadrant `DP-RFF` 32 chiều chuẩn đơn vị, $\Delta_2 = 2/n_k$).
- Nhánh `1D` (tương thích nhãn và đặc trưng $P_k(X, Y)$ tại $t = 0$): `r_knn_disagree` (tỷ lệ bất đồng nhãn của $5$-NN cục bộ, phát hiện trực tiếp nhiễu lật nhãn mà không lộ tên lớp).

## 4. Cấu trúc thư mục `results/` và đặc tả 22 trường dữ liệu chuẩn

```text
results/
├── client_signals_550.jsonl                        # Tín hiệu riêng tư t=0 của 550 mẫu
├── data_signal_and_accuracy_labels.jsonl           # Tệp chuẩn hợp nhất: 15 tín hiệu + nhãn accuracy 12 thuật toán (550 dòng)
├── data_signal_and_accuracy_labels_summary.json    # Thống kê xếp hạng 12 thuật toán và kiểm toán toàn vẹn
├── signal_validation_550.json                      # Kiểm định bảo mật, bất biến hoán vị, ANOVA F và R^2 dự báo accuracy
├── raw_runs/                                       # Log hội tụ gốc: t123_sessions/session_1..5.jsonl và all12_550.jsonl
└── partition_visuals/                              # Biểu đồ nhiệt và ảnh minh họa 11 cách chia, 5 phép biến đổi
```

Tệp `results/data_signal_and_accuracy_labels.jsonl` gồm `550` dòng JSON xếp theo `(combo_id, seed)`, ghép `A_1..A_6` từ `t123_sessions` với `A_7..A_12` từ `all12_550.jsonl`, đã xóa sạch `client_label_counts` và ma trận `Y` cũ, không có `NaN/Inf`. Trong các mảng 12 phần tử, vị trí `m - 1` (`0..11`) ứng với thuật toán `algo_id = m` (`1..12`):

| STT | Tên trường | Kiểu & Kích thước | Mô tả ý nghĩa |
| :-: | :--- | :--- | :--- |
| `1` | `sample_key` | `str` | Khóa duy nhất `"{partition_name}__{transform_name}__seed{seed}"`. |
| `2` | `combo_id` | `int` (`0..54`) | Chỉ số tổ hợp `(partition_name, transform_name)` trong lưới `55` tổ hợp. |
| `3` | `session_id` | `int` (`1..5`) | Chỉ số phiên theo phép biến đổi (`110` mẫu/phiên). |
| `4` | `partition_name` | `str` | Tên hàm chia dữ liệu ngang giữa các client (`1` trong `11` hàm). |
| `5` | `transform_name` | `str` | Tên phép biến đổi cục bộ sau chia (`1` trong `5` hàm). |
| `6` | `seed` | `int` | Hạt giống gốc của mẫu (`[42, 101, ..., 909]`). |
| `7` | `num_clients` | `int` (`10`) | Số client tham gia liên kết ($K = 10$, cột `0..9`). |
| `8` | `model_name` | `str` (`"resnet20"`) | Kiến trúc mạng huấn luyện hội tụ. |
| `9` | `signal_names` | `list[str]` (`15`) | Tên 15 tín hiệu theo đúng thứ tự hàng `0..14` của `data_signals`. |
| `10` | `data_signals` | `float[15][10]` | Giá trị 15 tín hiệu tại $t = 0$ trên từng client `0..9` (làm tròn 6 chữ số). |
| `11` | `data_signals_summary` | `dict[15][4]` | Thống kê `mean, std, min, max` ngang qua 10 client cho từng tín hiệu (làm tròn 4 chữ số). |
| `12` | `algo_index_map` | `dict[str, str]` (`12`) | Ánh xạ `"1".."12"` sang tên 12 thuật toán thuộc `T1..T6`. |
| `13` | `accuracy_mean` | `float[12]` | **Nhãn mục tiêu chính:** độ chính xác val trung bình 10 client tại vòng đạt đỉnh của 12 thuật toán. |
| `14` | `accuracy_per_client` | `float[12][10]` | Độ chính xác val trên từng client `0..9` của từng thuật toán (trung bình hàng bằng `accuracy_mean`). |
| `15` | `best_algo_id` | `int` (`1..12`) | `algo_id` đạt giá trị cao nhất trong `accuracy_mean`. |
| `16` | `best_algo_name` | `str` | Tên thuật toán ứng với `best_algo_id`. |
| `17` | `top3_algo_ids` | `int[3]` | Ba `algo_id` có `accuracy_mean` cao nhất xếp giảm dần. |
| `18` | `top3_algo_names` | `str[3]` | Tên 3 thuật toán ứng với `top3_algo_ids`. |
| `19` | `algo_ranking_desc` | `int[12]` | Xếp hạng toàn bộ 12 `algo_id` theo `accuracy_mean` giảm dần. |
| `20` | `best_algo_per_client` | `int[10]` | `algo_id` có accuracy cục bộ cao nhất cho riêng từng `Client 0..9`. |
| `21` | `stopped_rounds` | `int[12]` (`1..30`) | Vòng dừng thực tế của 12 thuật toán (`patience = 5` hoặc chạm vòng `30`). |
| `22` | `best_rounds` | `int[12]` (`1..30`) | Vòng đạt đỉnh `accuracy_mean` của 12 thuật toán. |

Ví dụ rút gọn bản ghi đầu tiên (`combo_id = 0, seed = 42`):
```json
{
  "sample_key": "balanced_iid__identity__seed42",
  "combo_id": 0, "session_id": 1, "partition_name": "balanced_iid", "transform_name": "identity",
  "seed": 42, "num_clients": 10, "model_name": "resnet20",
  "signal_names": ["log_n_eff", "r_dup", "S_entropy", "HD_uniform", "m_missing_tau5", "log_IR_capped", "label_peer_align", "mu_luminance", "sigma_contrast", "r_clip_sat", "r_hf_noise", "edge_anisotropy", "vendi_diversity", "feat_mmd_peer", "r_knn_disagree"],
  "data_signals": [[0.973278, "... 10 cột Client 0..9 ..."], "... 15 hàng tín hiệu ..."],
  "data_signals_summary": {"log_n_eff": {"mean": 0.9733, "std": 0.0002, "min": 0.973, "max": 0.9736}, "...": {}},
  "algo_index_map": {"1": "FedDisco", "2": "FedImp", "...": "...", "12": "ShapFed-WA"},
  "accuracy_mean": [0.7584, 0.7629, 0.7599, 0.7585, 0.7595, 0.759, 0.7523, 0.7571, 0.7281, 0.765, 0.7544, 0.7554],
  "accuracy_per_client": [[0.762, 0.725, 0.768, 0.775, 0.771, 0.747, 0.758, 0.745, 0.762, 0.771], "... 12 hàng ..."],
  "best_algo_id": 10, "best_algo_name": "RegSimAgg",
  "top3_algo_ids": [10, 2, 3], "top3_algo_names": ["RegSimAgg", "FedImp", "FedLA"],
  "algo_ranking_desc": [10, 2, 3, 5, 6, 4, 1, 8, 12, 11, 7, 9],
  "best_algo_per_client": [2, 2, 10, 5, 1, 4, 10, 10, 6, 10],
  "stopped_rounds": [21, 22, 22, 21, 20, 24, 24, 24, 27, 26, 23, 21],
  "best_rounds": [16, 17, 17, 16, 15, 19, 19, 19, 22, 21, 18, 16]
}
```

## 5. Kết quả thực nghiệm trên 550 mẫu

### 5.1. Hiệu năng hội tụ của 12 thuật toán (`results/data_signal_and_accuracy_labels_summary.json`)

| ID | Thuật toán | Nhóm | `Mean Acc` TB (`± Std`) | Thắng `Top-1` (`550` mẫu) | Vào `Top-3` | Hạng TB (`1..12`) | `Avg Regret` | Vòng đỉnh / dừng TB |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `FedDisco` | `T1` | `53.03% ± 16.64%` | `61` (`11.09%`) | `169` (`30.73%`) | `5.809` | `6.92%` | `17.66` / `21.32` |
| `2` | `FedImp` | `T1` | `54.46% ± 16.50%` | `48` (`8.73%`) | `183` (`33.27%`) | `5.362` | `5.50%` | `17.67` / `21.42` |
| `3` | `FedLA` | `T1` | `54.38% ± 16.48%` | `46` (`8.36%`) | `153` (`27.82%`) | `5.433` | `5.57%` | `17.47` / `21.15` |
| `4` | `FedGBE` | `T2` | `52.37% ± 18.56%` | `37` (`6.73%`) | `129` (`23.45%`) | `6.282` | `7.59%` | `18.75` / `22.07` |
| `5` | **`FedA2W`** | `T2` | **`55.50% ± 16.40%`** | `57` (`10.36%`) | `188` (`34.18%`) | **`5.029`** | **`4.45%`** | `19.74` / `23.03` |
| `6` | `FedAAW` | `T3` | `54.99% ± 16.97%` | `82` (`14.91%`) | **`197` (`35.82%`)** | `5.075` | `4.96%` | `18.84` / `22.22` |
| `7` | `FedAWARE` | `T4` | `31.09% ± 17.99%` | `9` (`1.64%`) | `32` (`5.82%`) | `10.031` | `28.86%` | `10.27` / `14.65` |
| `8` | `FedAWA` | `T4` | `55.20% ± 16.31%` | `46` (`8.36%`) | `177` (`32.18%`) | `5.078` | `4.76%` | `18.01` / `21.63` |
| `9` | `FedMGDA+` | `T4` | `35.51% ± 20.13%` | `6` (`1.09%`) | `21` (`3.82%`) | `10.476` | `24.44%` | `13.56` / `17.64` |
| `10` | **`RegSimAgg`** | `T5` | `50.78% ± 19.72%` | **`90` (`16.36%`)** | `164` (`29.82%`) | `6.275` | `9.17%` | `16.14` / `20.20` |
| `11` | `FedCW` | `T5` | `50.08% ± 18.10%` | `10` (`1.82%`) | `44` (`8.00%`) | `7.876` | `9.87%` | `13.53` / `18.09` |
| `12` | `ShapFed-WA` | `T6` | `54.23% ± 16.79%` | `58` (`10.55%`) | `193` (`35.09%`) | `5.275` | `5.73%` | `19.16` / `22.62` |

- Không có thuật toán đơn lẻ nào dẫn đầu trên toàn lưới: `FedA2W` đạt trung bình cao nhất (`55.50%`) nhưng chỉ thắng Top-1 ở `10.36%` số mẫu; `RegSimAgg` thắng Top-1 nhiều nhất (`90 / 550` mẫu, `16.36%`) nhưng tụt sâu khi khuyết lớp cứng nên trung bình chỉ đạt `50.78%`. Trần lý tưởng **Oracle 12 thuật toán đạt `59.95%`**, cao hơn `FedA2W` `+4.45` điểm phần trăm và cao hơn chọn ngẫu nhiên (`50.14%`) `+9.81` điểm phần trăm.
- Hai nhánh tín hiệu bổ trợ rõ rệt: nhóm `T1..T3` thắng `330 / 550` mẫu (`60.00%`, Oracle riêng `59.16%`), nhóm `T4..T6` vượt toàn bộ `T1..T3` trên `219 / 550` mẫu (`39.82%`, hòa `1` mẫu, Oracle riêng `58.41%`).
- Phân hóa theo cấu trúc dữ liệu: `RegSimAgg` dẫn đầu khi nhãn cân bằng hoặc chỉ lệch cỡ mẫu/cụm ảnh (`balanced_iid` `67.15%`, `log_normal_quantity` `69.19%`, `fds_embedding` `68.46%`) và thắng Top-1 nhiều nhất dưới `30%` nhiễu lật nhãn (`32` lần, trong khi `FedA2W` giữ trung bình cao nhất `51.59%`); `FedAAW` đứng đầu trên `majority_skew` (`71.24%`), `coupled_qty_label` (`42.89%`) và nhiễu ảnh Gaussian (`22` lần thắng); `FedA2W` và `ShapFed-WA` chiếm ưu thế trên nhóm Dirichlet liên tục; `FedAWA` dẫn đầu trên `brightness_contrast_shift` (`62.92%`) và `left_tail_overfit` (`52.75%`); `FedImp` (`57.43%`) và `FedDisco` (`23/50` trận thắng) mạnh nhất trên `rare_class_isolated`; `FedAWARE` đứng đầu khi khuyết cứng 8/10 lớp `pathological_k2` (`25.96%`).

### 5.2. Kiểm định bộ 15 tín hiệu riêng tư (`results/signal_validation_550.json`)
Qua `275` phép thử hoán vị tên lớp ngẫu nhiên, sai số của `data_signals` bằng `0.0` tuyệt đối và che chắn `100%` (`1,424 / 1,424`) ô hiện diện hiếm `1..4`. Trong đánh giá `Leave-One-Seed-Out 10-Fold`, bộ tín hiệu định danh đúng `99.64%` trên 11 cách chia, `100.00%` trên 4 biến đổi miền ảnh, `99.64%` trên 5 phép biến đổi và **`99.45%` (`547 / 550` mẫu)** trên cả 55 tổ hợp (so với `42.91%` của `Y_t123` cũ), đồng thời giải thích **`82.68%`** phương sai vector `accuracy_mean` 12 thuật toán ($R^2 = 0.8268$; đạt `RidgeCV R^2 = 0.7266` ở chế độ `Unseen-Combo 5-Fold`).

## 6. Thiết kế truy hồi Top-$K$ mẫu tương đồng cho giai đoạn sau (`N = 550`)

Để vector đại diện cho mỗi mẫu không phụ thuộc vào thứ tự đánh số hay số lượng client $K$, ta ghép 4 thống kê (`mean, std, min, max`) của 15 tín hiệu trong `data_signals_summary` theo thứ tự `signal_names` thành vector $v_i \in \mathbb{R}^{60}$. Toàn bộ kho `550` mẫu tạo thành ma trận `[550 x 60]` (`264 KB`). Với quy mô $N = 550$, Tầng 2 luôn quét phẳng chính xác `100%` trên mảng `float64` kèm `np.argpartition` (`0.075 ms` mỗi truy vấn trên CPU), không cần các cấu trúc chỉ mục xấp xỉ như `FAISS IVF-PQ` hay `HNSW`.

### 6.1. Hai mốc đối chứng cơ sở (`Baseline 1` và `Baseline 2`)
1. `Baseline 1` (`Raw + Euclid L2`): Đo khoảng cách Euclid gốc $\|v_q - v_i\|_2$ trực tiếp trên vector thô chưa chuẩn hóa.
2. `Baseline 2` (`Min-Max [0, 1] + Euclid L2`): Quy đổi từng chiều về đoạn `[0, 1]` theo cực trị của tập `Train` trước khi tính khoảng cách Euclid:
   $$v'_{i,j} = \operatorname{clip}\!\left(\frac{v_{i,j} - v_{\min,j}^{\text{train}}}{\max\!\left(v_{\max,j}^{\text{train}} - v_{\min,j}^{\text{train}},\, 10^{-6}\right)},\, 0,\, 1\right), \qquad d_{\text{MinMax}}(q, i) = \|v'_q - v'_i\|_2$$

### 6.2. Phương án chính ở Tầng 1: Phép chiếu hạng thấp `L-NCA` ($r = 16$)
So sánh hai phương pháp học phép chiếu hạng thấp tốt nhất ở Tầng 1 là `LMNN-R` (Weinberger & Saul, 2009) và `L-NCA` (nhánh tuyến tính của `ModernNCA`, Ye et al., ICLR 2025), **`L-NCA` được chọn làm phương án chuẩn duy nhất** vì khái quát hóa tốt hơn hẳn sang các tổ hợp Non-IID chưa từng gặp (`Unseen-Combo`: khớp biến đổi đạt `39.64%..40.00%` so với `29.09%..30.91%` của `LMNN-R`), đạt đỉnh khớp `55` tổ hợp trong lưới (`99.09%..99.27%`), tránh được hiện tượng quá khớp của mạng sâu `PLR + MLP` khi $N_{\text{train}} < 1,000$, và huấn luyện được trên cả nhãn tổ hợp rời rạc lẫn nhãn liên tục 12 chiều `accuracy_mean`.

Quy trình 3 bước của `L-NCA` trên tập `Train`:
1. Chuẩn hóa Z-score chặn sàn nhiễu `0.01` (với mẫu truy vấn mới từ bên ngoài, kẹp thêm $z_{q,j} \leftarrow \operatorname{clip}(z_{q,j}, -5, 5)$ để chặn gai ngoại lai):
   $$z_{i,j} = \frac{v_{i,j} - \mu_j}{\max(\sigma_j,\, 0.01)}$$
2. Khởi tạo ma trận chiếu $L \in \mathbb{R}^{16 \times 60}$ bằng 16 thành phần SVD đầu của không gian Z-score đã nhân trọng số độ nhạy Ridge làm mềm $\tilde{w}_j = \sqrt{w_j}$ (với $w_j \propto \|B_{j,:}\|_2$, $B = (Z^T Z + 10 I_{60})^{-1} Z^T (A - \bar{A})$).
3. Huấn luyện phép chiếu $\tilde{x}_i = \operatorname{BatchNorm1d}(L z_i) \in \mathbb{R}^{16}$ bằng `AdamW` (`lr = 1e-2`, `weight_decay = 1e-2`) cực đại hóa hợp lý log láng giềng mềm (`Soft-NN`) với logit khoảng cách Euclid **không bình phương** $-\|\tilde{x}_i - \tilde{x}_j\|_2$ (hoặc tối ưu MSE $\sum_j \alpha_{ij} A_j$ trực tiếp trên `accuracy_mean` khi kho mẫu không gắn nhãn tổ hợp).

### 6.3. Hai lựa chọn độ đo ở Tầng 2 (`Euclid L2` và `Manhattan L1`) và quy tắc chống rò rỉ
Trên không gian `60` chiều chưa nén, `Manhattan (L1)` bị sụt từ `10` đến `18` điểm phần trăm ở bài toán `Unseen-Combo` do cộng tuyến tính nhiễu lệch nhẹ của 36 chiều nhánh nhãn/cỡ mẫu. Khi Tầng 1 đã qua `L-NCA` lọc nhiễu và nén xuống `16` chiều chuẩn hóa lô, nhược điểm đó biến mất và cả hai độ đo ở Tầng 2 đều phát huy thế mạnh riêng:
- `L-NCA + Euclid (L2)`: $\|\tilde{x}_q - \tilde{x}_i\|_2$, khớp chính xác với mặt cầu xác suất đã tối ưu trong hàm mục tiêu huấn luyện `L-NCA` và bất biến với phép quay trực giao.
- `L-NCA + Manhattan (L1)`: $\|\tilde{x}_q - \tilde{x}_i\|_1 = \sum_{r=1}^{16} |\tilde{x}_{q,r} - \tilde{x}_{i,r}|$, bền hơn trước dao động đuôi nặng của các thống kê biên `min / max` giữa các seed, cho độ chính xác nhỉnh hơn nhẹ trên cả hai chế độ kiểm tra.
- Hai họ độ đo không sử dụng: `Cosine Similarity` (ép vector lên mặt cầu đơn vị làm mất cường độ lệch Non-IID $\|\tilde{x}\|_2$) và `Chebyshev L_inf` (chỉ nhìn 1 chiều lệch cực đại, bỏ sót các chiều còn lại).
- **Quy tắc chống rò rỉ dữ liệu (`Anti-Data-Leakage`):** Khi tách `550` mẫu thành tập `Train` (kho ví dụ cho LLM) và tập `Test` (mẫu chấm điểm độc lập), toàn bộ tham số $(v_{\min}, v_{\max}, \mu, \sigma, B, L, \text{BatchNorm1d})$ bắt buộc chỉ được tính trên tập `Train`.

### 6.4. Bảng đối chiếu thực nghiệm rút gọn trên `550` mẫu (`GroupKFold` không rò rỉ)

| Phương án Tầng 1 + Độ đo Tầng 2 | Tham số Tầng 1 | `LOSO 10-Fold` Khớp `55` tổ hợp (`Top-1`) | `LOSO 10-Fold` Khớp `5` biến đổi (`Top-1`) | `LOSO 10-Fold` Acc chọn thuật toán (`9-NN`) | `Unseen-Combo 5-Fold` Khớp biến đổi mới (`Top-1`) | `Unseen-Combo 5-Fold` Acc chọn thuật toán (`15-NN`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Baseline 1`: `Raw` + `Euclid (L2)`** | `0` | `93.09%` | `97.45%` | `55.63%` | `31.45%` | `55.84%` |
| **`Baseline 2`: `Min-Max [0, 1]` + `Euclid (L2)`** | `120` | `95.82%` | `98.00%` | `56.26%` | `35.64%` | `55.73%` |
| **`L-NCA` ($r = 16$) + `Euclid (L2)`** | `1,112` | **`99.09%`** | **`99.64%`** | `56.22%` | `39.64%` | `55.26%` |
| **`L-NCA` ($r = 16$) + `Manhattan (L1)`** | `1,112` | **`99.27%`** | **`99.64%`** | **`56.40%`** | **`40.00%`** | `55.27%` |
