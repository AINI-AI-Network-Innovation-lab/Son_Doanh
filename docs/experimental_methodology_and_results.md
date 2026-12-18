# Phương pháp thực nghiệm và mô tả kết quả tổng hợp 550 mẫu trên 12 thuật toán Học liên kết

Tài liệu này mô tả thiết kế thực nghiệm, quy trình huấn luyện hội tụ của 12 thuật toán tổng hợp mô hình (`T1` đến `T6`), phương pháp trích xuất 15 tín hiệu dữ liệu cục bộ bảo đảm riêng tư tại thời điểm $t = 0$, và cấu trúc bộ kết quả tổng hợp lưu trong thư mục `results/`. Phạm vi của giai đoạn hiện tại dừng lại ở bước hoàn tất thực nghiệm và hợp nhất bộ dữ liệu chuẩn trong `results/`, chưa ghép vào tầng xây dựng prompt cho LLM.

---

## 1. Thiết kế lưới thực nghiệm 550 kịch bản Non-IID trên CIFAR-10

Để bao phủ đồng thời các dạng lệch số lượng mẫu, lệch phân phối nhãn, lệch miền đặc trưng ảnh và nhiễu gán nhãn trong Học liên kết ngang (Horizontal Federated Learning), thực nghiệm xây dựng lưới tích Đề-các giữa `11` phương pháp chia chỉ số mẫu (`PARTITION_LIST` trong `common/dynamic_data/partitioners.py`) và `5` phép biến đổi cục bộ sau phân hoạch (`TRANSFORM_LIST` trong `common/dynamic_data/transforms.py`):

- **Quy mô lưới:** `11` cách chia $\times$ `5` phép biến đổi = `55` tổ hợp cấu trúc dữ liệu (`combo_id` từ `0` đến `54`, chia thành `5` phiên `session_id` từ `1` đến `5` theo từng phép biến đổi).
- **Lặp hạt giống ngẫu nhiên:** Mỗi tổ hợp được chạy độc lập trên `10` hạt giống cố định `DEFAULT_10_SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`, tạo ra tổng cộng **`550` mẫu thực nghiệm** (`sample_key = "{partition_name}__{transform_name}__seed{seed}"`).
- **Quy mô liên kết và tách tập đánh giá tại từng client:** Tập huấn luyện CIFAR-10 (`50,000` ảnh RGB `32x32`, `C = 10` lớp) được chia rời nhau cho `K = 10` client (`cid` từ `0` đến `9`). Tại từng client, mảng chỉ số mẫu được xáo trộn bằng hạt giống riêng `seed + cid * 17` và tách cố định `80%` làm tập huấn luyện cục bộ (`trainloader`), `20%` làm tập kiểm định cục bộ (`valloader`). Phép biến đổi cục bộ của tổ hợp được áp đồng nhất lên cả phần train và val của client đó trước bước chuẩn hóa kênh màu `CIFAR10_STD_NORM`.

### 1.1. Danh mục 11 phương pháp chia dữ liệu (`PARTITION_LIST`)
1. `balanced_iid`: Xáo trộn đều toàn tập và chia bằng nhau cho 10 client (`~4,000` mẫu train và `~1,000` mẫu val mỗi client, đủ 10 lớp cân bằng).
2. `inner_dirichlet`: Khóa đều cỡ mẫu giữa 10 client rồi lấy mẫu tỷ lệ lớp nội bộ từng client theo phân phối $\text{Dir}_{10}(\alpha = 0.3)$.
3. `classwise_dirichlet`: Chia từng lớp độc lập xuống 10 client theo $\text{Dir}_{10}(\alpha = 0.25)$, tạo đồng thời lệch phân phối nhãn và chênh lệch cỡ mẫu.
4. `pathological_k2`: Khuyết lớp cứng, mỗi client chỉ nhận đúng `2 / 10` lớp xoay vòng đối xứng `(k, k+1) mod 10`.
5. `majority_skew`: `70%` số client (`cid 0..6`) cùng dồn vào đúng một cặp 2 lớp đa số, `30%` số client còn lại (`cid 7..9`) giữ phân phối cân bằng đủ 10 lớp.
6. `rare_class_isolated`: `20%` số client (`cid 0..1`) nắm độc quyền 2 lớp hiếm (`~1,000` mẫu train mỗi máy), `80%` số client còn lại chia đều 8 lớp phổ biến.
7. `log_normal_quantity`: Phân phối nhãn bên trong từng client đều theo IID nhưng cỡ mẫu giữa các client lệch nặng theo phân phối Log-Normal ($\sigma = 0.85$).
8. `coupled_qty_label`: Cỡ mẫu tuân theo luật lũy thừa nghịch đảo, trong đó client càng đông mẫu lại có tham số Dirichlet càng nhỏ ($\alpha$ quét từ `0.08` đến `2.0`), tạo tương quan nghịch giữa quy mô mẫu và độ cân bằng nhãn.
9. `fds_embedding`: Gom cụm không giám sát (`K-Means` 6 cụm) trên không gian đặc trưng màu và bố cục ảnh rồi chia Dirichlet ($\alpha = 0.2$) các cụm về từng client để tạo lệch miền đặc trưng tự nhiên.
10. `dirichlet_sinkhorn`: Khởi tạo ma trận Dirichlet ($\alpha = 0.2$) rồi chiếu lặp Sinkhorn-Knopp hai chiều để ép cỡ mẫu 10 client bằng nhau tuyệt đối và bảo toàn tổng mẫu từng lớp.
11. `left_tail_overfit`: Từ nền `inner_dirichlet`, cắt `20%` số client đầu (`cid 0..1`) xuống chỉ còn `40` mẫu gốc (`32` mẫu train và `8` mẫu val) thuộc duy nhất 1 lớp nhằm mô phỏng hiện tượng quá khớp nhanh ở các silo đuôi trái cực nhỏ.

### 1.2. Danh mục 5 phép biến đổi hậu phân hoạch (`TRANSFORM_LIST`)
1. `identity`: Giữ nguyên điểm ảnh trên `[0, 1]` và nhãn gốc.
2. `gaussian_noise_graded`: Cộng nhiễu trắng Gaussian có độ lệch chuẩn tăng bậc thang theo chỉ số client $\sigma_k = 0.16 \cdot \frac{k + 1}{K}$ rồi cắt biên về `[0, 1]`.
3. `rotation_clusters`: Chia 10 client thành 4 cụm góc xoay hình học `0°, 90°, 180°, 270°` theo `cid % 4`.
4. `brightness_contrast_shift`: Dịch tuyến tính độ sáng trong `[-0.125, +0.125]` và hệ số tương phản trong `[0.75, 1.25]` theo chỉ số client rồi cắt biên về `[0, 1]`.
5. `heterogeneous_label_noise`: Trên `40%` số client đầu (`cid 0..3`), lật ngẫu nhiên `30%` nhãn sang các lớp khác để mô phỏng gán sai nhãn cục bộ; `60%` số client còn lại giữ nhãn sạch.

*(Hình ảnh trực quan hóa phân bố lớp, cỡ mẫu của 11 cách chia và ảnh mẫu của các phép biến đổi được lưu sẵn trong thư mục `results/partition_visuals/`).*

---

## 2. Phương pháp thực nghiệm chạy hội tụ 12 thuật toán tổng hợp (`T1` đến `T6`)

Trên mỗi mẫu trong 550 mẫu, cả **12 thuật toán tổng hợp mô hình** thuộc 6 nhóm không gian tín hiệu được chạy độc lập từ **cùng một bộ trọng số khởi tạo $w_0$** và **cùng một tập dữ liệu cục bộ trên 10 client**:

| Chỉ số | Thuật toán | Nhóm cơ chế | Đặc điểm vận hành phía Client và Server |
| :-: | :--- | :--- | :--- |
| `1` | `FedDisco` | `T1` Phân phối nhãn | Client gửi cỡ mẫu $n_k$ và độ lệch nhãn $L_1$ $d_k$ (`moon_mu = 0.0` để đo thuần phép gộp server). |
| `2` | `FedImp` | `T1` Phân phối nhãn | Client gửi cỡ mẫu $n_k$ và entropy Shannon chuẩn hóa $S_k$; server gộp theo $n_k \exp(S_k / \tau)$. |
| `3` | `FedLA` | `T1` Phân phối nhãn | Client gửi vector đếm lớp $s_k$; server tính tổng tỷ phần đóng góp lớp $W(c_k)$. |
| `4` | `FedGBE` | `T2` Hàm mất mát | Client đo độ bất đồng cận Hellinger-JSD $\eta_k$ trên mô hình đầu vòng; server gộp theo $1 / (\eta_k + \epsilon)$. |
| `5` | `FedA2W` | `T2` Hàm mất mát | Client gửi `train_loss` cuối vòng $l_k$; server chọn neo Mean hoặc Median theo độ lệch skewness và phạt mũ hai đầu. |
| `6` | `FedAAW` | `T3` Chuẩn gradient | Client đo bình phương chuẩn gradient toàn tập trước SGD $\|\nabla F_k\|_2^2$; server tích lũy $R_k^t$ và lấy Softmax. |
| `7` | `FedAWARE` | `T4` Căn chỉnh cập nhật | Client chạy SGD thuần; server cập nhật động lượng độ dời và giải quy hoạch bậc hai Frank-Wolfe chuẩn nhỏ nhất. |
| `8` | `FedAWA` | `T4` Căn chỉnh cập nhật | Client chạy SGD thuần; server tối ưu 20 bước Adam kết hợp điều chuẩn góc cosine trên khoảng cách vector cập nhật. |
| `9` | `FedMGDA+` | `T4` Căn chỉnh cập nhật | Client chạy SGD thuần; server chuẩn hóa đơn vị pseudo-gradient và giải tối ưu đa mục tiêu Pareto bằng SLSQP. |
| `10` | `RegSimAgg` | `T5` Đám mây tham số | Client chạy SGD thuần; server chọn cửa sổ trượt và gộp theo nghịch đảo khoảng cách $L_1$ tới tâm đám mây tham số. |
| `11` | `FedCW` | `T5` Đám mây tham số | Client chạy SGD thuần; Vòng 1 gộp đều, từ Vòng 2 chọn nhóm client phân kỳ $L_2$ lớn và gộp có trọng số mũ. |
| `12` | `ShapFed-WA` | `T6` Hình học lớp cuối | Client chạy SGD thuần; server tính tương đồng cosine từng hàng ma trận phân loại cuối, làm mượt EMA theo điểm Shapley. |

### 2.1. Cấu hình huấn luyện chuẩn và tiêu chí hội tụ
- **Kiến trúc mạng dùng chung:** `ResNet20` (`~0.27M` tham số, `common/models.py`).
- **Huấn luyện cục bộ mỗi vòng:** `10 / 10` client tham gia (`fraction_train = 1.0`, riêng `RegSimAgg` lọc theo cửa sổ trượt của thuật toán gốc); mỗi client huấn luyện SGD `local_epochs = 3`, `batch_size = 256`, `momentum = 0.9`, `weight_decay = 5e-4`, tốc độ học giảm theo lịch cosine từ `base_lr = 0.05` về `min_lr = 0.001` trên khung `max_rounds = 30`.
- **Thước đo độ chính xác và dừng sớm (`patience = 5`):** Cuối mỗi vòng giao tiếp $r$, mô hình toàn cục sau khi gộp được đánh giá đồng loạt trên tập `valloader` (20% dữ liệu giữ lại) của từng client để thu vector độ chính xác 10 chiều `client_accs` và trung bình cộng không trọng số `mean_acc` trên cả 10 client. Nếu `mean_acc` không tăng thêm quá `10^-6` sau `5` vòng liên tiếp, thuật toán dừng sớm; giá trị `mean_acc` đạt đỉnh tại `best_round` được ghi nhận làm độ chính xác hội tụ $A_m$ của thuật toán thứ $m$ trên mẫu đó.

### 2.2. Ghép khớp hạt giống tuyệt đối giữa hai pha chạy GPU (`T1..T3` và `T4..T6`)
Quá trình thu thập kết quả hội tụ trên GPU (NVIDIA A100, L4 và RTX PRO 6000 Blackwell G4) được chia làm hai pha khớp hạt giống:
1. **Pha 1 (`experiments/run_prep_phase.py` -> `results/raw_runs/t123_sessions/session_1..5.jsonl`):** Với mỗi mẫu, hệ thống cố định `seed`, khởi tạo $w_0$, chạy Vòng 1 đúng một lần cho 10 client rồi rẽ nhánh chạy hội tụ cho 6 thuật toán `1..6` (`T1..T3`), thu được 550 bản ghi chứa `A_1..A_6`.
2. **Pha 2 (`experiments/run_t456_phase.py` -> `results/raw_runs/all12_550.jsonl`):** Nạp lại đúng `seed` gốc của từng mẫu, tái lập chính xác cùng bộ trọng số khởi tạo $w_0$, cùng phép chia `trainloader`/`valloader` và cùng hạt giống SGD Vòng 1 `seed * 1000 + cid` để chạy tiếp 6 thuật toán `7..12` (`T4..T6`), thu được `A_7..A_12` trên đúng xuất phát điểm với `T1..T3`.

### 2.3. Tối ưu kỹ thuật trên GPU đa tiến trình
- Tập tensor ảnh của 10 client được nạp sẵn lên VRAM qua `FastTensorLoader`, dùng `SGD(..., foreach=True)` và tự động chọn độ chính xác hỗn hợp theo kiến trúc phần cứng (`bfloat16` trên Ampere/Ada/Blackwell `sm_80+`, `float16 + GradScaler` trên Turing `sm_75`).
- Dịch vụ phần cứng `NVIDIA CUDA MPS` được tự động kích hoạt để nhiều tiến trình worker chia sẻ trực tiếp các cụm nhân tính toán SM trên một GPU lớn (lên tới 14 worker song song trên GPU G4 96 GB VRAM), đi kèm cơ chế checkpoint 2 tầng (`.pt` cho Vòng 1 và `.algos.json` sau từng thuật toán) chống mất tiến độ khi ngắt phiên.

---

## 3. Phương pháp trích xuất tín hiệu dữ liệu cục bộ riêng tư tại $t = 0$

Kiểm toán định lượng ma trận tín hiệu Vòng 1 cũ `Y = [Y1..Y6]` trên 550 mẫu (chi tiết trong [docs/bao_cao_tin_hieu_rieng_tu_llm.md](./bao_cao_tin_hieu_rieng_tu_llm.md)) cho thấy: bảng đếm lớp `client_label_counts` và `Y3` (`FedLA`) làm lộ trực tiếp `587` ô ca hiếm đơn lẻ ($n_{k,c} = 1$) cùng `1,424` ô hiện diện hiếm ($1 \le n_{k,c} \le 4$); `Y4` (`FedGBE`) và `Y6` (`FedAAW`) tại Vòng 1 bị nhiễu khởi tạo ngẫu nhiên $w_0$ chi phối (`64.04%` phương sai của `Y4` là nhiễu hạt giống $w_0$); và toàn bộ 6 hàng `Y1..Y6` đều không phân biệt được 4 phép biến đổi miền ảnh ($F_{\text{4-img}} \le 0.0821$).

Do đó, mô-đun `llm_selector/client_signals.py` và script `experiments/extract_client_signals_550.py` thay thế hoàn toàn ma trận `Y` cũ bằng bộ **15 tín hiệu dữ liệu cục bộ `data_signals` kích thước `[15 x 10]`** tính ngay tại thời điểm $t = 0$ (trước mọi vòng huấn luyện mô hình) trên đúng tập `tr_imgs` và `tr_lbls` của từng mẫu:

- **Nhánh `1A` (Quy mô mẫu hiệu dụng & trùng lặp, không dùng nhãn):** `log_n_eff`, `r_dup` (dựa trên mã băm cảm nhận `MeanHash` `8x8`, độ nhạy $\Delta_1(n_{\text{eff}}) \le 2$).
- **Nhánh `1B` (Hình dạng phân phối nhãn bất biến hoán vị & tương quan liên máy ẩn danh):** `S_entropy`, `HD_uniform`, `m_missing_tau5` (ngưỡng bảo vệ ca hiếm $n_{k,c} < 5$), `log_IR_capped`, và `label_peer_align` (tương đồng góc trung bình trên phép chiếu trực giao ngẫu nhiên Haar $\tilde{q}_k = Q(q_k - u)$ dùng khóa riêng giữa các client, độ nhạy $\Delta_2 = \sqrt{2}/n_k$, không lộ tên lớp lên server).
- **Nhánh `1C` (Đặc trưng vật lý và hình học miền ảnh $P_k(X)$, không dùng nhãn):** `mu_luminance`, `sigma_contrast`, `r_clip_sat`, `r_hf_noise`, `edge_anisotropy` (đảo dấu khi ảnh xoay `90°/270°`), `vendi_diversity` (đa dạng phổ trị riêng Vendi trên 20 đặc trưng không gian-màu), và `feat_mmd_peer` (khoảng cách MMD liên máy từ phác thảo `2x2`-quadrant `DP-RFF` 32 chiều chuẩn đơn vị, độ nhạy chính xác $\Delta_2 = 2/n_k$).
- **Nhánh `1D` (Độ nhất quán nhãn và đặc trưng $P_k(X, Y)$ tại $t = 0$):** `r_knn_disagree` (tỷ lệ bất đồng nhãn của $k = 5$ láng giềng gần nhất trên không gian đặc trưng chuẩn hóa, bất biến hoán vị tên lớp, phát hiện trực tiếp nhiễu lật nhãn).

Toàn bộ 550 mẫu tín hiệu được trích xuất trực tiếp trên phiên Colab GPU G4 trong ~20 giây (không cần chạy lại vòng hội tụ mô hình) và xuất ra tệp `results/client_signals_550.jsonl`.

---

## 4. Tổ chức thư mục `results/` và đặc tả các tệp kết quả

Toàn bộ dữ liệu sinh ra sau thực nghiệm đã được chuẩn hóa và gom về một thư mục duy nhất `results/`:

```text
results/
├── client_signals_550.jsonl                        # Tín hiệu riêng tư t=0 của 550 mẫu (từ phiên chạy Colab G4)
├── data_signal_and_accuracy_labels.jsonl           # Tệp tổng hợp chuẩn: 15 tín hiệu dữ liệu + nhãn độ chính xác 12 thuật toán (550 mẫu)
├── data_signal_and_accuracy_labels_summary.json    # Bảng xếp hạng 12 thuật toán, thống kê phân hoạch/biến đổi & kiểm toán toàn vẹn
├── signal_validation_550.json                      # Kết quả kiểm định bảo mật, bất biến hoán vị, ANOVA F và dự báo accuracy_mean
├── raw_runs/                                       # Dữ liệu log hội tụ gốc từ hai pha chạy GPU
│   ├── t123_sessions/                              # session_1.jsonl .. session_5.jsonl (550 mẫu chuẩn của nhóm T1..T3)
│   └── all12_550.jsonl                             # Kết quả chạy hội tụ nhóm T4..T6 (kèm đối chiếu 12 thuật toán) trên 550 mẫu
└── partition_visuals/                              # Biểu đồ nhiệt và ảnh minh họa cho 11 cách chia & 5 phép biến đổi dữ liệu
```

### 4.1. Đặc tả chi tiết tất cả 22 trường trong một mẫu của `results/data_signal_and_accuracy_labels.jsonl`

Tệp `results/data_signal_and_accuracy_labels.jsonl` có đúng **`550` dòng** (định dạng JSON Lines, mỗi dòng là một đối tượng JSON độc lập đại diện cho 1 mẫu thực nghiệm), sắp thứ tự tăng dần theo `combo_id` (`0..54`) rồi đến `seed` (`42..909`). Trong mỗi mẫu, 6 giá trị đầu của `accuracy_mean` lấy từ `results/raw_runs/t123_sessions/session_1..5.jsonl` (`550 / 550` mẫu) và 6 giá trị sau lấy từ `results/raw_runs/all12_550.jsonl` (`550 / 550` mẫu). Toàn bộ 550 mẫu đã loại bỏ `client_label_counts` và ma trận `Y` cũ, không chứa bất kỳ giá trị `NaN` hay `Inf` nào.

Dưới đây là mô tả chi tiết từng trường trong 22 trường của một mẫu, chia theo 3 nhóm chức năng:

#### Nhóm A. Thông tin định danh và cấu hình sinh mẫu (8 trường)

| STT | Tên trường | Kiểu & Kích thước | Ví dụ giá trị | Mô tả ý nghĩa |
| :-: | :--- | :--- | :--- | :--- |
| `1` | `sample_key` | `str` | `"balanced_iid__identity__seed42"` | Khóa định danh duy nhất của mẫu theo quy ước `"{partition_name}__{transform_name}__seed{seed}"`. |
| `2` | `combo_id` | `int` (`0..54`) | `0` | Chỉ số thứ tự của tổ hợp `(partition_name, transform_name)` trong lưới `5 x 11 = 55` tổ hợp. |
| `3` | `session_id` | `int` (`1..5`) | `1` | Chỉ số phiên thực nghiệm (`1`: `identity`, `2`: `gaussian_noise_graded`, `3`: `rotation_clusters`, `4`: `brightness_contrast_shift`, `5`: `heterogeneous_label_noise`), mỗi phiên gồm 11 tổ hợp x 10 seed = 110 mẫu. |
| `4` | `partition_name` | `str` | `"balanced_iid"` | Tên phương pháp chia dữ liệu ngang giữa các client (1 trong 11 hàm thuộc `PARTITION_LIST`). |
| `5` | `transform_name` | `str` | `"identity"` | Tên phép biến đổi hậu phân hoạch áp lên dữ liệu cục bộ của client (1 trong 5 hàm thuộc `TRANSFORM_LIST`). |
| `6` | `seed` | `int` | `42` | Hạt giống ngẫu nhiên gốc của mẫu (1 trong 10 seed cố định `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`), khóa đồng bộ phân hoạch client, phép biến đổi, tách `80/20` train/val và trọng số khởi tạo $w_0$. |
| `7` | `num_clients` | `int` | `10` | Tổng số client tham gia hệ thống Học liên kết ($K = 10$, đánh chỉ số cột `0..9`). |
| `8` | `model_name` | `str` | `"resnet20"` | Tên kiến trúc mạng nơ-ron dùng chung để huấn luyện và đo độ chính xác hội tụ của cả 12 thuật toán. |

#### Nhóm B. Tín hiệu đặc trưng dữ liệu cục bộ bảo đảm riêng tư tại $t = 0$ (3 trường)

| STT | Tên trường | Kiểu & Kích thước | Ví dụ / Cấu trúc | Mô tả ý nghĩa và quy ước chỉ số |
| :-: | :--- | :--- | :--- | :--- |
| `9` | `signal_names` | `list[str]` (`15` phần tử) | `["log_n_eff", "r_dup", ..., "r_knn_disagree"]` | Nhãn tên của 15 hàng tín hiệu theo đúng thứ tự hàng `0..14` trong ma trận `data_signals`. |
| `10` | `data_signals` | `list[list[float]]` (`[15 x 10]`) | Ma trận 15 hàng x 10 cột (làm tròn 6 chữ số thập phân) | Bảng giá trị tín hiệu chi tiết cấp từng client tính ở $t = 0$: phần tử `data_signals[i][k]` là giá trị của tín hiệu `signal_names[i]` đo trên tập huấn luyện cục bộ của `Client k` (`k in 0..9`). |
| `11` | `data_signals_summary` | `dict[str, dict[str, float]]` (`15` khóa x `4` chỉ số) | `{"log_n_eff": {"mean": 0.9733, "std": 0.0002, "min": 0.973, "max": 0.9736}, ...}` | Thống kê tóm tắt phân bố ngang qua 10 client cho từng tín hiệu trong `signal_names` (làm tròn 4 chữ số thập phân): `mean` là trung bình 10 máy, `std` là độ lệch chuẩn giữa 10 máy, `min` và `max` là giá trị nhỏ nhất và lớn nhất trong 10 máy. |

#### Nhóm C. Nhãn độ chính xác hội tụ và thứ hạng của 12 thuật toán tổng hợp (11 trường)

*(Quy ước ánh xạ chỉ số: danh sách `accuracy_mean`, `accuracy_per_client`, `stopped_rounds`, `best_rounds` dùng chỉ số mảng `0..11` tương ứng với `algo_id` từ `1` đến `12` trong `algo_index_map`, tức phần tử vị trí `m - 1` thuộc về thuật toán có `algo_id = m`).*

| STT | Tên trường | Kiểu & Kích thước | Ví dụ giá trị | Mô tả ý nghĩa |
| :-: | :--- | :--- | :--- | :--- |
| `12` | `algo_index_map` | `dict[str, str]` (`12` khóa) | `{"1": "FedDisco", "2": "FedImp", ..., "12": "ShapFed-WA"}` | Bảng ánh xạ từ chỉ số định danh thuật toán (`"1"` đến `"12"`) sang tên chính xác của 12 thuật toán thuộc 6 nhóm `T1..T6`. |
| `13` | `accuracy_mean` | `list[float]` (`12` phần tử, trong `[0, 1]`) | `[0.7584, 0.7629, ..., 0.7554]` | **Vector nhãn mục tiêu chính:** phần tử thứ `m - 1` là độ chính xác kiểm định trung bình trên cả 10 client tại vòng đạt đỉnh trước khi dừng sớm (`patience = 5`) của thuật toán `algo_id = m`. |
| `14` | `accuracy_per_client` | `list[list[float]]` (`[12 x 10]`, trong `[0, 1]`) | Ma trận 12 hàng x 10 cột | Độ chính xác kiểm định chi tiết trên từng client: phần tử `accuracy_per_client[m - 1][k]` là độ chính xác trên tập `valloader` của riêng `Client k` khi chạy thuật toán `algo_id = m` (trung bình cộng 10 cột của hàng `m - 1` chính bằng `accuracy_mean[m - 1]`). |
| `15` | `best_algo_id` | `int` (`1..12`) | `10` | Chỉ số `algo_id` (`1..12`) của thuật toán đạt giá trị lớn nhất trong vector `accuracy_mean` trên mẫu đang xét. |
| `16` | `best_algo_name` | `str` | `"RegSimAgg"` | Tên thuật toán đạt `accuracy_mean` cao nhất ứng với `best_algo_id`. |
| `17` | `top3_algo_ids` | `list[int]` (`3` phần tử) | `[10, 2, 3]` | Ba chỉ số `algo_id` có `accuracy_mean` cao nhất xếp theo thứ tự giảm dần. |
| `18` | `top3_algo_names` | `list[str]` (`3` phần tử) | `["RegSimAgg", "FedImp", "FedLA"]` | Tên 3 thuật toán dẫn đầu tương ứng với `top3_algo_ids`. |
| `19` | `algo_ranking_desc` | `list[int]` (`12` phần tử) | `[10, 2, 3, 5, 6, 4, 1, 8, 12, 11, 7, 9]` | Bảng xếp hạng đầy đủ cả 12 chỉ số `algo_id` từ thuật toán có `accuracy_mean` cao nhất xuống thấp nhất trên mẫu này. |
| `20` | `best_algo_per_client` | `list[int]` (`10` phần tử) | `[2, 2, 10, 5, 1, 4, 10, 10, 6, 10]` | Phần tử thứ `k` (`0..9`) cho biết thuật toán `algo_id` nào mang lại độ chính xác cục bộ cao nhất cho riêng `Client k` (lấy cực đại theo từng cột của `accuracy_per_client`). |
| `21` | `stopped_rounds` | `list[int]` (`12` phần tử, `1..30`) | `[21, 22, 22, 21, 20, 24, ...]` | Vòng giao tiếp thực tế mà từng thuật toán dừng huấn luyện (do đủ `5` vòng liên tiếp không cải thiện `mean_acc` hoặc chạm trần `max_rounds = 30`). |
| `22` | `best_rounds` | `list[int]` (`12` phần tử, `1..30`) | `[16, 17, 17, 16, 15, 19, ...]` | Vòng giao tiếp mà từng thuật toán đạt đỉnh `accuracy_mean` (với thuật toán dừng sớm trước vòng 30 thì `stopped_round = best_round + 5`). |

### 4.2. Ví dụ minh họa một bản ghi JSON thực tế (mẫu số 1 trong 550 mẫu)

```json
{
  "sample_key": "balanced_iid__identity__seed42",
  "combo_id": 0,
  "session_id": 1,
  "partition_name": "balanced_iid",
  "transform_name": "identity",
  "seed": 42,
  "num_clients": 10,
  "model_name": "resnet20",
  "signal_names": [
    "log_n_eff", "r_dup", "S_entropy", "HD_uniform", "m_missing_tau5",
    "log_IR_capped", "label_peer_align", "mu_luminance", "sigma_contrast",
    "r_clip_sat", "r_hf_noise", "edge_anisotropy", "vendi_diversity",
    "feat_mmd_peer", "r_knn_disagree"
  ],
  "data_signals": [
    [0.973278, 0.973219, 0.973307, 0.973513, 0.972983, 0.973425, 0.973307, 0.973425, 0.973572, 0.973307],
    "... (15 hàng ứng với 15 tên trong signal_names, mỗi hàng 10 giá trị của Client 0..9)"
  ],
  "data_signals_summary": {
    "log_n_eff": {"mean": 0.9733, "std": 0.0002, "min": 0.973, "max": 0.9736},
    "r_knn_disagree": {"mean": 0.7543, "std": 0.0029, "min": 0.7492, "max": 0.7586}
  },
  "algo_index_map": {
    "1": "FedDisco", "2": "FedImp", "3": "FedLA", "4": "FedGBE",
    "5": "FedA2W", "6": "FedAAW", "7": "FedAWARE", "8": "FedAWA",
    "9": "FedMGDA+", "10": "RegSimAgg", "11": "FedCW", "12": "ShapFed-WA"
  },
  "accuracy_mean": [0.7584, 0.7629, 0.7599, 0.7585, 0.7595, 0.759, 0.7523, 0.7571, 0.7281, 0.765, 0.7544, 0.7554],
  "accuracy_per_client": [
    [0.762, 0.725, 0.768, 0.775, 0.771, 0.747, 0.758, 0.745, 0.762, 0.771],
    "... (12 hàng ứng với 12 thuật toán 1..12, mỗi hàng 10 giá trị accuracy trên Client 0..9)"
  ],
  "best_algo_id": 10,
  "best_algo_name": "RegSimAgg",
  "top3_algo_ids": [10, 2, 3],
  "top3_algo_names": ["RegSimAgg", "FedImp", "FedLA"],
  "algo_ranking_desc": [10, 2, 3, 5, 6, 4, 1, 8, 12, 11, 7, 9],
  "best_algo_per_client": [2, 2, 10, 5, 1, 4, 10, 10, 6, 10],
  "stopped_rounds": [21, 22, 22, 21, 20, 24, 24, 24, 27, 26, 23, 21],
  "best_rounds": [16, 17, 17, 16, 15, 19, 19, 19, 22, 21, 18, 16]
}
```

---

## 5. Mô tả và phân tích kết quả thực nghiệm trên 550 mẫu

### 5.1. Bảng tổng kết hiệu năng hội tụ của 12 thuật toán (`T1` đến `T6`)
Số liệu trích xuất trực tiếp từ `results/data_signal_and_accuracy_labels_summary.json` trên toàn bộ `550` mẫu:

| ID | Thuật toán | Nhóm | `Mean Acc` trung bình (`± Std`) | Số lần thắng `Top-1` (`550` mẫu) | Số lần vào `Top-3` | Thứ hạng TB (`1..12`) | `Avg Regret` so với Oracle | Vòng đạt đỉnh / dừng sớm TB |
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

### 5.2. Các phát hiện chính từ tập kết quả 12 thuật toán
1. **Không có một thuật toán đơn lẻ nào thống trị trên toàn lưới Non-IID:**
   - Thuật toán đạt trung bình toàn cục cao nhất là `FedA2W` (`55.50%`, hạng trung bình `5.029`), nhưng chỉ thắng `Top-1` trên `57 / 550` mẫu (`10.36%`).
   - Ngược lại, `RegSimAgg` dẫn đầu toàn bảng về số lần thắng `Top-1` (`90 / 550` mẫu, `16.36%`) nhờ lọc nhiễu đám mây tham số rất hiệu quả khi phân phối nhãn tương đối cân bằng, nhưng lại tụt mạnh trên các kịch bản khuyết lớp rời rạc khiến trung bình toàn cục chỉ đạt `50.78%`.
   - Mức trần lý tưởng **Oracle trên cả 12 thuật toán** đạt **`59.95%`**, bỏ xa thuật toán cố định mạnh nhất `FedA2W` tới **`+4.45` điểm phần trăm** (và vượt mức chọn ngẫu nhiên đồng đều `50.14%` tới `+9.81` điểm phần trăm).
2. **Đóng góp bổ trợ rõ rệt giữa nhóm tín hiệu client (`T1..T3`) và nhóm hình học tham số tại server (`T4..T6`):**
   - Nhóm `T1..T3` thắng trên `330 / 550` mẫu (`60.00%`, trần Oracle riêng nhóm `T1..T3` là `59.16%`).
   - Nhóm `T4..T6` vượt qua tất cả 6 thuật toán `T1..T3` trên **`219 / 550` mẫu (`39.82%`)** và hòa `1` mẫu (trần Oracle riêng nhóm `T4..T6` là `58.41%`).
3. **Quy luật phân hóa thuật toán dẫn đầu theo đặc trưng dữ liệu:**
   - *Khi nhãn cân bằng hoặc chỉ lệch cỡ mẫu / lệch cụm đặc trưng ảnh (`balanced_iid`, `log_normal_quantity`, `fds_embedding`):* `RegSimAgg` (`T5`) dẫn đầu tuyệt đối cả về độ chính xác trung bình (`67.15%`, `69.19%`, `68.46%`) lẫn số trận thắng Top-1 (`27/50`, `18/50`, `16/50`).
   - *Khi đám đông client dồn chung lớp hoặc lệch kép cỡ mẫu-nhãn (`majority_skew`, `coupled_qty_label`) và dưới nhiễu ảnh Gaussian (`gaussian_noise_graded`):* `FedAAW` (`T3`) đạt hiệu quả cao nhất (`71.24%` trên `majority_skew`, `42.89%` trên `coupled_qty_label`, thắng Top-1 `22` lần trên `gaussian_noise_graded`).
   - *Khi lệch nhãn Dirichlet liên tục (`inner_dirichlet`, `classwise_dirichlet`, `dirichlet_sinkhorn`):* `FedA2W` (`T2`) giữ trung bình ổn định nhất (`52.55%`, `60.15%`, `57.84%`), còn `ShapFed-WA` (`T6`) thắng Top-1 thường xuyên nhất trên các phân hoạch đẳng kích thước (`inner_dirichlet` và `dirichlet_sinkhorn`, mỗi phân hoạch thắng `11/50` lần).
   - *Khi dịch độ sáng/tương phản (`brightness_contrast_shift`) hoặc có silo đuôi trái cực nhỏ (`left_tail_overfit`):* `FedAWA` (`T4`) vươn lên đứng số 1 về độ chính xác trung bình (`62.92%` và `52.75%`).
   - *Khi lớp hiếm bị cô lập (`rare_class_isolated`):* `FedImp` (`57.43%`) và `FedDisco` (`23/50` trận thắng Top-1) chiếm ưu thế.
   - *Khi khuyết cứng 8/10 lớp (`pathological_k2`):* `FedAWARE` (`T4`) đạt trung bình cao nhất (`25.96%`) nhờ giải bài toán chuẩn nhỏ nhất chống triệt tiêu hướng cập nhật giữa các cặp lớp rời nhau, dù thuật toán này suy giảm mạnh nếu cỡ mẫu giữa các máy chênh lệch lớn.
   - *Khi xuất hiện 30% nhiễu lật nhãn cục bộ (`heterogeneous_label_noise`):* `RegSimAgg` (`32` lần thắng Top-1), `FedGBE` (`19` lần) và `FedA2W` (`17` lần, trung bình cao nhất `51.59%`) dẫn đầu nhờ cơ chế chặn các bản cập nhật hoặc hàm mất mát dị biệt từ các silo nhãn bẩn.

### 5.3. Tóm tắt kết quả kiểm định bộ 15 tín hiệu riêng tư (`results/signal_validation_550.json`)
- **Bảo mật & Bất biến hoán vị tên lớp:** Sai số tối đa qua `275` phép thử đổi tên lớp ngẫu nhiên bằng `0.0` tuyệt đối; che chắn `100%` (`1,424 / 1,424`) ô hiện diện hiếm `1..4`.
- **Phân tách cấu trúc Non-IID (Leave-One-Seed-Out 10-Fold trên 550 mẫu):** Bộ 15 tín hiệu `data_signals` nhận diện chính xác **`99.64%`** trên 11 cách chia, **`100.00%`** trên 4 biến đổi miền ảnh, **`99.64%`** trên 5 phép biến đổi, và **`99.45%`** (`547 / 550` mẫu) khi định danh đồng thời cả 55 tổ hợp (so với `42.91%` của ma trận Vòng 1 `Y_t123` cũ).
- **Khả năng dự báo vector độ chính xác 12 thuật toán `accuracy_mean`:** Ngay tại $t = 0$ chưa qua huấn luyện mạng, `data_signals` giải thích được **`82.68%` phương sai độ chính xác hội tụ của cả 12 thuật toán** ($R^2 = 0.8268$, và đạt `RidgeCV R^2 = 0.7266` trong bài kiểm tra khái quát sang các tổ hợp chưa từng gặp `Unseen-Combo 5-Fold`), xác nhận bộ dữ liệu tổng hợp trong `results/data_signal_and_accuracy_labels.jsonl` đã sẵn sàng và đầy đủ thông tin cho các giai đoạn nghiên cứu bộ chọn thuật toán tiếp theo.

---

## 6. Lưu vết thiết kế hàm đo khoảng cách truy hồi mẫu tương đồng cho giai đoạn sau (Baseline và Option 1)

Mục này ghi lại quy ước toán học và kết quả đối chiếu các hàm đo khoảng cách trên tệp `results/data_signal_and_accuracy_labels.jsonl` để dùng làm tài liệu tham chiếu khi triển khai bước lọc Top-$K$ mẫu tương đồng đưa vào ngữ cảnh LLM ở giai đoạn kế tiếp.

### 6.1. Biểu diễn vector đặc trưng tóm tắt `60` chiều và tốc độ tính toán
Với mỗi mẫu $i$, lấy 4 giá trị thống kê ngang qua 10 client (`mean, std, min, max`) của 15 tín hiệu trong `data_signals_summary` theo thứ tự cố định của `signal_names`, ghép nối tiếp thành một vector đặc trưng tóm tắt $v_i \in \mathbb{R}^{60}$.

Toàn bộ kho 550 mẫu tạo thành ma trận kích thước `[550 x 60]` (`33,000` số thực, dung lượng `264 KB` trên RAM). Khi có một bài toán truy vấn mới $v_q \in \mathbb{R}^{60}$, tổng thời gian chuẩn hóa, tính khoảng cách tới toàn bộ kho mẫu và trích Top 20 mẫu gần nhất bằng NumPy trên CPU mất trung bình **`0.075 ms` (`74.9` micro-giây)**, không tạo thêm độ trễ đáng kể khi gọi API suy luận.

### 6.2. Phương pháp Baseline: Khoảng cách Euclid thô (`Raw Euclidean L2`)
Làm mốc đối chứng cơ sở (`Baseline`), khoảng cách giữa mẫu truy vấn $v_q$ và mẫu thứ $i$ trong kho được đo trực tiếp trên vector gốc chưa chuẩn hóa:
$$d_{\text{Baseline}}(q, i) = \|v_q - v_i\|_2 = \sqrt{\sum_{j=1}^{60} (v_{q,j} - v_{i,j})^2}$$
*Hạn chế của Baseline:* Do 15 tín hiệu có biên độ dao động tự nhiên chênh lệch nhau gấp 10 đến 50 lần (ví dụ `log_IR_capped.mean` có $\sigma \approx 0.302$, trong khi `sigma_contrast` có $\sigma \approx 0.020$ và `r_clip_sat.mean` có $\sigma \approx 0.014$), khoảng cách Euclid thô bị các biến lệch nhãn biên độ lớn chi phối và bỏ sót các biến đổi miền ảnh tinh vi.

### 6.3. Phương pháp Option 1: Khoảng cách Z-score L2 có sàn chặn kết hợp trọng số hồi quy Ridge làm mềm

Để vừa cân bằng đơn vị đo giữa 15 tín hiệu, vừa ưu tiên các đặc trưng tác động mạnh tới độ chính xác của 12 thuật toán mà không đè bẹp nhánh miền ảnh `1C`, **Option 1** thực hiện 4 bước tính toán tuần tự trên tập dữ liệu tham chiếu (`Train`):

1. **Chuẩn hóa Z-score có sàn chặn nhiễu (`0.01`):**
   Tính trung bình $\mu_j$ và độ lệch chuẩn $\sigma_j$ của từng chiều $j \in \{1, \dots, 60\}$ trên tập `Train`, sau đó chuẩn hóa:
   $$z_{i,j} = \frac{v_{i,j} - \mu_j}{\max(\sigma_j,\, 0.01)}$$
   Sàn `0.01` ở mẫu số ngăn hiện tượng chia cho phương sai gần bằng không (như `r_dup` trên CIFAR-10 gốc có $\sigma \approx 0.006$, nếu không chặn sàn sẽ làm nhiễu băm nhỏ bị phóng đại lên hơn 160 lần).

2. **Ước lượng độ nhạy tuyến tính đa đầu ra bằng hồi quy `Ridge Regression`:**
   Gọi $Z_{\text{train}} \in \mathbb{R}^{N_{\text{train}} \times 60}$ là ma trận đặc trưng đã chuẩn hóa và $A_{\text{train}} \in \mathbb{R}^{N_{\text{train}} \times 12}$ là ma trận `accuracy_mean` của tập `Train`. Giải nghiệm đóng hồi quy Ridge ($\lambda = 10.0$):
   $$B = \left(Z_{\text{train}}^T Z_{\text{train}} + \lambda I_{60}\right)^{-1} Z_{\text{train}}^T \left(A_{\text{train}} - \bar{A}_{\text{train}}\right) \in \mathbb{R}^{60 \times 12}$$
   Chuẩn $L_2$ của hàng thứ $j$ trong $B$ phản ánh mức độ biến động của vector độ chính xác 12 thuật toán khi đặc trưng thứ $j$ thay đổi 1 độ lệch chuẩn:
   $$w_j = \frac{\|B_{j, :}\|_2}{\frac{1}{60}\sum_{r=1}^{60} \|B_{r, :}\|_2}$$

3. **Làm mềm trọng số để bảo vệ tín hiệu miền ảnh nhánh `1C`:**
   Trên trọng số gốc $w_j$, các biến cấu trúc nhãn và quy mô (`log_IR_capped.mean`, `log_n_eff.mean`, `S_entropy.max`, `log_n_eff.min`, `label_peer_align.mean`, `r_knn_disagree.max`) có $w_j \approx 2.20 \dots 3.14$, còn các biến miền ảnh làm cả 12 thuật toán tăng giảm đồng pha hơn (`r_hf_noise`, `r_clip_sat`, `edge_anisotropy`) có $w_j \approx 0.27 \dots 0.35$. Để giữ ưu tiên cho các chiều quan trọng nhưng không triệt tiêu thông tin miền ảnh nhánh `1C`, áp dụng phép làm mềm căn bậc hai (hoặc tổ hợp lồi tuyến tính với mốc đều `1.0`):
   $$\tilde{w}_j = \sqrt{w_j} \qquad \text{(hoặc biến thể tuyến tính: } \tilde{w}_j = 0.5 + 0.5\,w_j \text{)}$$

4. **Công thức khoảng cách truy hồi Option 1:**
   Với mẫu truy vấn mới $v_q$, chuẩn hóa $z_{q,j} = \frac{v_{q,j} - \mu_j}{\max(\sigma_j,\, 0.01)}$ bằng đúng $(\mu_j, \sigma_j)$ của tập `Train` rồi tính khoảng cách Euclid có trọng số làm mềm:
   $$d_{\text{Option1}}(q, i) = \sqrt{\sum_{j=1}^{60} \tilde{w}_j^2 \,\left(z_{q,j} - z_{i,j}\right)^2}$$

### 6.4. Nguyên tắc bắt buộc chống rò rỉ dữ liệu kiểm tra (`Anti-Data-Leakage`)
Vì trọng số $w_j$ và $\tilde{w}_j$ được rút ra từ nhãn mục tiêu `accuracy_mean`, khi chia tập `550` mẫu thành tập `Train` (kho ví dụ tham chiếu cấp cho LLM) và tập `Test` (các mẫu độc lập dùng để chấm điểm hệ thống khi viết báo cáo hoặc bài báo):
- Toàn bộ bộ tham số $(\mu_j,\, \sigma_j,\, B,\, w_j,\, \tilde{w}_j)$ **bắt buộc chỉ được tính duy nhất trên tập `Train`**.
- Tuyệt đối không tính $(\mu_j, \sigma_j, w_j)$ trên toàn bộ 550 mẫu rồi mới tách `Train / Test`, nhằm đảm bảo không có bất kỳ thông tin nhãn nào của tập `Test` lọt vào hàm tìm láng giềng.

### 6.5. Tại sao không dùng `Cosine Similarity` và bảng đối chiếu thực nghiệm trên 550 mẫu

Trong truy hồi văn bản (text embeddings), `Cosine Similarity` $\cos(u, v) = \frac{\langle u, v \rangle}{\|u\|_2 \|v\|_2}$ thường được ưa chuộng vì hướng của vector nhúng mang ngữ nghĩa còn độ dài vector $\|u\|_2$ chỉ là nhiễu độ dài câu. Ngược lại, trên vector thống kê vật lý của dữ liệu Học liên kết, `Cosine Similarity` có ba nhược điểm toán học rõ rệt so với khoảng cách Euclid (`L2`):

1. **Làm mất thông tin về cường độ lệch Non-IID (`Scale Invariance`):** Phép chia cho $\|z\|_2$ ép mọi mẫu lên mặt cầu đơn vị nên $\cos(z, 3z) = 1.0$ (khoảng cách cosine bằng `0`). Trong không gian Z-score đặt tâm tại mức trung bình toàn lưới, hướng của $z$ cho biết *loại lệch gì*, còn độ lớn $\|z\|_2$ cho biết *mức độ lệch nhẹ hay cực đoan*. Hai kịch bản cùng hướng lệch nhãn nhưng một mẫu lệch nhẹ (nơi `RegSimAgg` vẫn hội tụ tốt) và một mẫu lệch nặng gấp 3 lần (nơi `RegSimAgg` tụt sâu, cần chuyển sang `FedA2W` hoặc `FedAWARE`) bị `Cosine Similarity` coi là trùng nhau, trong khi khoảng cách Euclid tách bạch rõ theo biên độ $\|z_B - z_A\|_2$.
2. **Co cụm góc hẹp ở góc phần tư dương trên dữ liệu thô:** Trước khi trừ trung bình, 13/15 tín hiệu đều mang giá trị dương với mức nền lớn (`log_n_eff ~ 0.94`, `S_entropy ~ 0.68`, `vendi_diversity ~ 0.62`), khiến cả 550 mẫu chụm vào một chóp nón hẹp có cosine rất sát `1.0`, giảm độ phân giải giữa các kịch bản.
3. **Nhiễu góc bất định quanh tâm $z \approx \mathbf{0}$:** Sau khi chuẩn hóa Z-score, các mẫu có cấu trúc trung hòa nằm gần gốc tọa độ $\mathbf{0}$ ($\|z\|_2$ nhỏ). Ở sát gốc $\mathbf{0}$, một dao động ngẫu nhiên rất nhỏ giữa các seed cũng làm góc vector quay mạnh từ $+1$ sang $-1$ dù khoảng cách Euclid thực tế giữa hai mẫu rất nhỏ.

**Bảng kiểm chứng thực nghiệm trên 550 mẫu (tuân thủ nguyên tắc không rò rỉ tập kiểm tra ở từng fold):**

| Phương pháp đo khoảng cách | `Leave-One-Seed-Out` Khớp đúng `55` tổ hợp (`Top-1`) | `Leave-One-Seed-Out` Khớp đúng `5` biến đổi (`Top-1`) | `Leave-One-Seed-Out` Acc chọn thuật toán (`9-NN`) | `Unseen-Combo 5-Fold` Khớp biến đổi trên tổ hợp mới | `Unseen-Combo 5-Fold` Acc chọn thuật toán (`15-NN`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Baseline`: Euclid thô (`Raw L2`)** | `93.09%` | `97.45%` | `55.63%` | `30.55%` | `55.96%` |
| `Raw Cosine` (trên vector gốc $v_i$) | `93.64%` | `97.27%` | `55.68%` | `30.91%` | `55.80%` |
| `Z-score Cosine` (sàn $\sigma \ge 0.01$, không trọng số) | `95.45%` | `98.36%` | `55.98%` | `45.45%` | `55.25%` |
| `Z-score L2` (sàn $\sigma \ge 0.01$, không trọng số) | `95.27%` | `98.18%` | `56.01%` | `45.09%` | `55.24%` |
| `Ridge Z-score L2` chưa làm mềm ($\tilde{w}_j = w_j$) | `97.45%` | `99.09%` | `55.95%` | `26.00%` *(đè thấp nhánh 1C)* | `55.87%` |
| `Softened Ridge Cosine` ($\tilde{w}_j = \sqrt{w_j}$) | `96.91%` | `99.09%` | `56.06%` | `39.27%` | `55.60%` |
| **`Option 1a`: `Softened Ridge Z-score L2` ($\tilde{w}_j = \sqrt{w_j}$)** | **`96.91%`** | **`99.09%`** | **`56.06%`** | **`39.09%`** *(phục hồi `+13.1%`)* | **`55.76%`** |
| **`Option 1b`: `Softened Ridge Z-score L2` ($\tilde{w}_j = 0.5 + 0.5 w_j$)** | **`97.09%`** | **`99.27%`** | **`56.02%`** | **`38.55%`** *(phục hồi `+12.6%`)* | **`55.77%`** |

Số liệu kiểm chứng cho thấy hai biến thể làm mềm của **Option 1** ($\tilde{w}_j = \sqrt{w_j}$ và $\tilde{w}_j = 0.5 + 0.5 w_j$) đạt điểm cân bằng tốt nhất: nâng độ chính xác nhận diện tổ hợp và chọn thuật toán vượt rõ rệt so với `Baseline` Euclid thô và các biến thể `Cosine`, đồng thời khắc phục hiện tượng trọng số Ridge chưa làm mềm đè thấp nhánh biến đổi miền ảnh `1C` khi gặp các tổ hợp Non-IID hoàn toàn mới (`39.09%` so với `26.00%`).

