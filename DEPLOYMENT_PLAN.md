# Kế Hoạch Triển Khai 21 Thuật Toán Còn Lại (Deployment Plan)

Tài liệu này định nghĩa lộ trình triển khai mã nguồn Flower (`flwr >= 1.36.0`) cho **21 thuật toán** chưa deploy trong `algo/`, sử dụng chung kiến trúc `common/` và cấu trúc `source/` đã chuẩn hóa.

---

## Nguyên tắc triển khai thống nhất

1. **Benchmark nền tảng chung**: Mặc định sử dụng CIFAR-10 phân mảnh Non-IID theo Dirichlet (`alpha = 0.5`, `num-partitions = 10`) từ `common.data.load_cifar10_partition` và mạng `common.models.SimpleCNN` (hoặc mạng chuyên biệt nếu thuật toán yêu cầu như feature extractor cho `FedMMD` hay classification head / ViT cho `FedWAvg`).
2. **Tái sử dụng `common/`**:
   - Mọi phép trung bình trọng số state_dict đều dùng `common.training.weighted_state_dict_average` hoặc `WeightedFedAvg.aggregate_weighted_replies` để đảm bảo xử lý đúng integer buffers (`BatchNorm.num_batches_tracked`).
   - Các thuật toán chỉ khác ở bước tổng hợp tại server (`aggregate_train`) chỉ cần tùy biến `source/strategy.py` và gửi thêm tối đa 1–2 metric vô hướng từ `source/client_app.py`.
3. **Kiểm thử tối thiểu cho mỗi thuật toán khi hoàn thành**:
   - Chạy kiểm thử nhanh với `num-server-rounds = 3`, `num-partitions = 5`, `local-epochs = 1` bằng `flwr run .` không lỗi và log được `accuracy`, `loss`.
   - Cập nhật trạng thái từ `🚧` sang `✅` trong `ALGORITHMS_STATUS.md` và `README.md` của thuật toán đó.

---

## Phase 1 — Server-side Weighted Aggregation dựa trên thống kê đơn giản (5 thuật toán)
> **Độ phức tạp:** Thấp | **Ưu tiên:** Cao nhất (chỉ cần gửi 1–2 scalar metrics hoặc phân phối nhãn từ client, không cần proxy data hay giải QP).

1. **`A2 / FedImp`** (`FedImp.pdf`)
   - **Client (`client_app.py`):** Tính normalized label entropy $S_i = -\sum_k p_{i,k}\log_C(p_{i,k})$ từ `train_labels` (dùng `common.data.compute_shannon_entropy`) và gửi kèm `"entropy": S_i`.
   - **Server (`strategy.py`):** Tính trọng số $\psi_i \propto D_i \cdot \exp(S_i / \tau)$ với tham số `impurity-tau`, tổng hợp bằng `aggregate_weighted_replies`.
2. **`A2 / FedEmerge`** (`FedEmerge.pdf`)
   - **Client (`client_app.py`):** Tính Shannon entropy $H_i$ trên phân phối nhãn cục bộ và gửi `"entropy": H_i`.
   - **Server (`strategy.py`):** Hỗ trợ 3 chế độ `scaling-mode` (`linear`: $H_i + \varepsilon$, `log`: $\log(H_i + \varepsilon)$, `softmax`: $\exp(\beta H_i)$) và biến thể hybrid $n_i^\alpha (H_i + \varepsilon)^\beta$.
3. **`A2 / FedLA`** (`FedLA.pdf`)
   - **Client (`client_app.py`):** Đếm số mẫu từng nhãn $S(c_i, l_j)$ và gửi vector `label_counts` (độ dài `num_classes`).
   - **Server (`strategy.py`):** Tính $S(l_j) = \sum_i S(c_i, l_j)$, $\theta(c_i, l_j) = S(c_i, l_j) / S(l_j)$ (bỏ qua lớp có $S(l_j)=0$), cộng dồn $\theta(c_i)$ và chuẩn hóa.
4. **`A3 / FedDAWA`** (`FedDAWA.pdf`)
   - **Client (`client_app.py`):** Sau khi train, đánh giá validation loss $L_k$ trên `valloader` và gửi `"val_loss": L_k` cùng `num-examples`.
   - **Server (`strategy.py`):** Tính $P_k = N_k / N_{\text{total}}$, $Q_k = \frac{1/(L_k + \varepsilon)}{\sum_j 1/(L_j + \varepsilon)}$, và tổ hợp lồi $\alpha_k = \beta P_k + (1 - \beta) Q_k$.
5. **`A3 / FedA2W`** (`FedA2W.pdf`)
   - **Client (`client_app.py`):** Gửi `train_loss` $l_i$ sau khi train cục bộ.
   - **Server (`strategy.py`):** Tính độ lệch phân phối `skewness` của $\{l_i\}$; chọn $cv = \text{mean}$ nếu $|sk| < 1$ hoặc $cv = \text{median}$ nếu $|sk| \ge 1$; tính $w_i = \exp(-pf \cdot |l_i - cv|)$ và chuẩn hóa.

---

## Phase 2 — Đánh giá chất lượng & đa tiêu chí tại Client/Server (3 thuật toán)
> **Độ phức tạp:** Trung bình | **Ưu tiên:** Cao.

6. **`A3 / FedNolowe`** (`FedNolowe.pdf`)
   - **Client:** Ghi nhận và chuẩn hóa local loss theo phân phối/min-max nội bộ hoặc gửi loss trước/sau train theo công thức bài báo.
   - **Server:** Áp dụng công thức normalized loss-based weighting của `FedNolowe.pdf`.
7. **`A3 / FedGBE`** (`FedGBE.pdf`)
   - **Client:** Tính moment bậc 1 ($\mathbb{E}[\ell]$) và bậc 2 ($\mathbb{E}[\ell^2]$) của per-sample loss để ước lượng cận khái quát hóa (generalization bound gap).
   - **Server:** Gán trọng số tỷ lệ nghịch với độ chênh lệch cận khái quát hóa (ưu tiên client có phân phối ổn định, ít nhiễu).
8. **`A3 / PMC-FL`** (`PMC-FL.pdf`)
   - **Client:** Gửi `num-examples` ($DS$) và số lượng nhãn khác nhau $\delta(\mathcal{D}_a)$ ($LD$).
   - **Server:** Tính thêm $MW$ từ khoảng cách chuẩn L2 $\|\Theta - \Theta_a\|_2$, chuẩn hóa từng tiêu chí về tổng = 1, sau đó áp dụng hàm điểm ưu tiên $f_m(\mathbf{c}) = \sum_{i=1}^m \prod_{j=1}^i c_{(j)}$ theo `criteria-order`.

---

## Phase 3 — Độ tương đồng mô hình, chọn lọc client & khoảng cách tham số (5 thuật toán)
> **Độ phức tạp:** Trung bình | **Đặc điểm:** Tính toán trực tiếp trên state_dict tại Server (`common.training.flatten_state_dict`).

9. **`A4 / FedCW`** (`FedCW.pdf`)
   - **Server (`configure_train` & `aggregate_train`):** Lưu `current_arrays`, tính khoảng cách Euclidean $d_i = \|w - w_i\|_2$ cho các client, cập nhật tỷ lệ chọn động $n_t = \max(\lceil N \cdot \alpha \exp(-\lambda t) \rceil, \text{min\_clients})$, chọn $n_t$ client có $d_i$ lớn nhất và tổng hợp theo $a_k \propto n_k \exp(\beta d_k)$.
10. **`A4 / RegSimAgg`** (`RegSimAgg.pdf`)
    - **Server:** Triển khai cơ chế chọn client theo cửa sổ trượt (sliding window) trên danh sách chỉ số ngẫu nhiên + tính trọng số tổng hợp có điều chuẩn theo độ tương đồng mô hình.
11. **`A4 / SimProx`** (`SimProx.pdf`)
    - **Client:** Lưu mô hình vòng trước $w_i^{\text{prev}}$ trong `context.state` để tính proximal gradient norm $g_i$ (hoặc gửi về server).
    - **Server:** Tính khoảng cách cặp giữa các client $\sigma$, dựng ma trận tương đồng Gaussian + Cosine $S_{ij}$ kết hợp $g_i$ để ra $\theta_i$.
12. **`A4 / FedWAvg`** (`FedWAvg1.pdf`)
    - **Client (`task.py` + `client_app.py`):** Hỗ trợ tùy chọn Adversarial Training (PGD $s$-step với tỷ lệ `adv-ratio` mẫu trong batch) trên kiến trúc CNN/ViT.
    - **Server (`strategy.py`):** Trích xuất riêng tham số lớp phân loại cuối ($g$ và $l_k$), tính cosine similarity $c_k = \frac{g \cdot l_k}{\|g\|_2 \|l_k\|_2}$ và trọng số Gibbs $w_k = \frac{\exp(q c_k)}{\sum_j \exp(q c_j)}$.
13. **`A4 / FedAAW`** (`FedAAW.pdf`)
    - **Client & Server:** Triển khai công thức xác định trọng số $p_k$ cực tiểu cận trên sai số hội tụ theo `FedAAW.pdf`.

---

## Phase 4 — Tối ưu hóa hướng cập nhật, Frank-Wolfe / QP & Feature Alignment (4 thuật toán)
> **Độ phức tạp:** Trung bình – Cao (yêu cầu bộ giải QP / Frank-Wolfe trên server hoặc chỉnh loss ở client).

14. **`A4 / FedMGDA+`** (`FedMGDA+.pdf`)
    - **Client:** Trả về pseudo-gradient $g_i = w^t - w_i^*$.
    - **Server:** Chuẩn hóa $\bar{g}_i = g_i / \|g_i\|_2$ và giải bài toán QP $\min_{\boldsymbol{\lambda} \in \Delta, \|\boldsymbol{\lambda} - \boldsymbol{\lambda}_0\|_\infty \le \epsilon} \|\sum_i \lambda_i \bar{g}_i\|_2^2$ (có thể dùng `scipy.optimize.minimize` hoặc projected gradient / Frank-Wolfe).
15. **`A4 / FedAWARE`** (`FedAWARE.pdf`)
    - **Client:** Trả về $g_i^t = x^{t,0} - x^{t,K}$.
    - **Server:** Duy trì bộ nhớ đệm momentum $m_i^t = (1-\alpha)m_i^{t-1} + \alpha g_i^t$ cho tất cả $N$ client (hỗ trợ partial participation), giải bài toán min-norm trong bao lồi bằng thuật toán **Frank-Wolfe**, và cập nhật $x^{t+1} = x^t - \eta_g d^t$.
16. **`A4 / FedAWA`** (`FedAWA.pdf`)
    - **Client & Server:** Thu thập client vectors $w_i - w^t$ và tối ưu vector trọng số tổng hợp trên server bằng gradient descent với regularization theo hướng mục tiêu toàn cục.
17. **`A4 / FedMMD`** (`FedMMD.pdf`)
    - **Client (`task.py`):** Cài đặt loss MMD (Maximum Mean Discrepancy) giữa đặc trưng lớp ẩn của mô hình cục bộ và mô hình toàn cục / phân phối tham chiếu, bổ sung thành phần regularizer vào vòng lặp train.

---

## Phase 5 — Đánh giá đóng góp với Proxy Data Server & Multi-Agent RL (4 thuật toán)
> **Độ phức tạp:** Cao nhất (cần tập proxy validation trên server, ước lượng Shapley hoặc mô hình RL/MAB qua nhiều vòng).

18. **`A5 / FedLaw`** (`FedLaw.pdf`)
    - **Server:** Chuẩn bị tập proxy validation nhỏ tại server (trích từ test/validation split tách riêng khỏi tập đánh giá cuối); ở mỗi round chạy tối ưu $(\gamma, \boldsymbol{\lambda})$ qua `law-epochs` bước trên proxy loss của mô hình tổ hợp tuyến tính $\gamma \sum_k \lambda_k w_k$.
19. **`A5 / ShapFed-WA`** (`ShapFed-WA.pdf`)
    - **Server:** Sử dụng tập proxy validation tại server và thuật toán lấy mẫu Monte Carlo / Permutation để ước lượng giá trị Shapley của từng client $w_k$, từ đó chuẩn hóa thành trọng số tổng hợp.
20. **`A5 / FedAvi`** (`FedAvi.pdf`)
    - **Client:** Trả về $|D_i|$, số lượng nhãn $|l_i|$, tổng bình phương batch loss $\sum_{b \in \mathcal{D}_i} \text{loss}^2$, và pseudo-gradient.
    - **Server:** Thực hiện vòng probe đầu tiên; các vòng sau tính $Cor_i$ (khoảng cách gradient với các client khác) và $Con_i$, gộp thành reward $R_i = \alpha Con_i - \beta Cor_i$, chọn client theo điểm UCB $U_i$ và tổng hợp mô hình theo trọng số $\lambda_{\text{tune}}^{(i)}$.
21. **`A5 / pFedMARL`** (`pFedMARL.pdf`)
    - **Client & Server:** Thiết kế môi trường trạng thái (state) và phần thưởng (reward) cho các agent cá nhân hóa, cài đặt mạng actor-critic / Q-network phối hợp chọn trọng số cá nhân hóa giữa các client theo `pFedMARL.pdf`.
