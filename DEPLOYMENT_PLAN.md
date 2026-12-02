# Kế Hoạch Triển Khai Code cho 11 Thuật Toán Còn Lại (`T1`–`T6`)

> **Trạng thái hiện tại:** ✅ **Đã hoàn thành 11/11 thuật toán** (`12/12` thuật toán `CHỌN` + `5/5` `Baseline`, tổng `17/17` thuật toán đã có code đầy đủ theo bài báo gốc). CIFAR-10 (`uoft-cs/cifar10`) đã tải về cache local.

Lộ trình hoàn thiện mã nguồn Flower (`flwr >= 1.36.0`) cho **11 thuật toán được chọn** (cùng `FedDisco` đã deploy ở `T1` và 5 đường cơ sở ở `Baseline/`), tuân thủ nghiêm ngặt các lưu ý kỹ thuật trong Mục 9 của [final-algorithm.html](./final-algorithm.html).

---

## Quy ước chung khi code vào `common/` & `algo/T*`

1. **Tái sử dụng `common/`**:
   - Mọi phép trung bình trọng số state_dict dùng `common.training.weighted_state_dict_average` hoặc `WeightedFedAvg.aggregate_weighted_replies` (xử lý an toàn integer buffers như `num_batches_tracked`).
   - Đặt seed cố định (`42`, `123`, `456`) và tách rõ phần tính trọng số ở `source/strategy.py` để vừa chạy độc lập bằng `flwr run .`, vừa gọi trực tiếp được trong bộ chạy thực nghiệm đối chứng `Same-Starting-Point` (Mục 8.3).
2. **Xử lý sẵn các bug đã phát hiện ở code hiện có**:
   - **`FedAdp` (`Baseline/FedAdp`)**: Đã vá dùng `client_rounds[cid]` ($c_i$) thay vì `server_round`.
   - **`FedDisco` (`T1/FedDisco`)**: Khi benchmark thuật toán weighting độc lập trong bộ 14 chiến lược, chạy với `moon-mu = 0.0` (tắt contrastive term của MOON).

---

## Phase 1 — Trục `T1` & `T2`: Thống kê Nhãn và Hàm Mất Mát (4 thuật toán)
> **Ưu tiên 1** — Giao tiếp nhẹ (1 scalar hoặc vector đếm nhãn), không cần lưu lịch sử phức tạp hay giải QP.

1. **`T1 / FedImp`** *(Ưu tiên 6 — CHỌN)*
   - **Client (`client_app.py`):** Tính normalized Shannon Entropy $S_i = -\sum_k p_{i,k}\log_C(p_{i,k})$ (quy ước $0\log 0 = 0$) và gửi `"entropy": S_i`, `"num-examples": |D_i|`.
   - **Server (`strategy.py`):** Tính $\psi_i = \frac{|D_i| e^{S_i / \tau}}{\sum_{i'} |D_{i'}| e^{S_{i'} / \tau}}$. **Bắt buộc trừ $S_{\max} = \max_i S_i$** trước khi lấy `exp()` để tránh overflow khi $\tau$ nhỏ.
2. **`T1 / FedLA`** *(Ưu tiên 9 — CHỌN CHUYÊN BIỆT)*
   - **Client (`client_app.py`):** Đếm số mẫu từng nhãn $S(c_i, l_j)$ và gửi vector `label_counts` độ dài $C$.
   - **Server (`strategy.py`):** Tính $S(l_j) = \sum_i S(c_i, l_j)$. Chỉ cộng trên các nhãn thực sự có mặt ($S(l_j) > 0$) để tránh chia cho 0: $W(c_i) = \sum_{j: S(l_j) > 0} \frac{S(c_i, l_j)}{S(l_j)}$, sau đó chuẩn hóa về tổng = 1.
3. **`T2 / FedGBE`** *(Ưu tiên 4 — CHỌN)*
   - **Client (`task.py`, `client_app.py`):** Sau local SGD, chạy một lượt đánh giá per-sample loss (hoặc tích lũy trên epoch cuối) để tính moment gốc bậc 2 $\mathbb{E}_P[L^2]$ và phương sai $\mathbb{V}_P[L^2]$, suy ra cận Hellinger $\eta_j^t$ theo Hệ quả 4.1 (`FedGBE.pdf`).
   - **Server (`strategy.py`):** Tính $w_j^t = (\eta_j^t + \varepsilon)^{-1} / \sum_k (\eta_k^t + \varepsilon)^{-1}$ (luôn cộng $\varepsilon > 0$ ở mẫu số tránh chia cho 0).
4. **`T2 / FedA2W`** *(Ưu tiên 11 — CHỌN CHUYÊN BIỆT)*
   - **Client (`client_app.py`):** Gửi `train_loss` $l_i$.
   - **Server (`strategy.py`):** Kiểm tra $|S_t| \ge 3$ khi tính `skewness` $sk$ (nếu $|S_t| < 3$ mặc định dùng Median); chọn $cv = \text{Mean}(L)$ nếu $|sk| < 1$ ngược lại $\text{Median}(L)$; tính $w_i = \exp(-pf \cdot |l_i - cv|)$ ($pf = 1.0$) và chuẩn hóa.

---

## Phase 2 — Trục `T5` & `T6`: Đám Mây Tham Số & Lớp Phân Loại Cuối (3 thuật toán)
> **Ưu tiên 2** — Tính toán trực tiếp trên state_dict tại Server, không cần sửa vòng lặp SGD tại Client.

5. **`T6 / ShapFed-WA`** *(Ưu tiên 7 — CHỌN)*
   - **Client (`client_app.py`):** Train chuẩn và gửi `state_dict` (hoặc toàn mạng) lên Server.
   - **Server (`strategy.py`):** Trích xuất riêng ma trận trọng số lớp phân loại cuối $\hat{w} \in \mathbb{R}^{P \times M}$ (cột theo từng lớp $j = 1 \dots M$), tính Class-Specific Shapley Values (CSSV) dạng đóng $O(nM)$ từ cosine $\Gamma_{i,j}$ (đặt cosine = 0 nếu cột gradient bằng 0), lấy trung bình $\gamma_i = \frac{1}{M}\sum_{j=1}^M \frac{1 + \Gamma_{i,j}}{2}$, chuẩn hóa $\tilde{\gamma}_i = \gamma_i / \sum_k \gamma_k$ để gộp toàn mạng.
6. **`T5 / RegSimAgg`** *(Ưu tiên 10 — CHỌN CHUYÊN BIỆT)*
   - **Client (`client_app.py`):** Train chuẩn và gửi `state_dict` + `num-examples`.
   - **Server (`strategy.py`):** Pha 1 ($r \le 10$): tính khoảng cách $L_1$ tới tâm đám mây $\bar{p}$ kết hợp cỡ mẫu ($w_c \propto u_c + v_c$). Pha 2 ($r > 10$): chia thêm cho độ biến thiên tham số lịch sử `||p_i_prev - p_i||_1 + eps` (lấy chuẩn dương!) và **chuẩn hóa lại $\sum w_c = 1$** (lưu ý Eq. 6 `RegSimAgg.pdf`).
7. **`T5 / FedCW`** *(Ưu tiên 12 — CHỌN CHUYÊN BIỆT)*
   - **Server (`strategy.py`):** Tính khoảng cách Euclid $d_k = \|w - w_k\|_2$ giữa mô hình toàn cục và client. Chuẩn hóa $d_k$ (chia cho $\max_k d_k + \varepsilon$ hoặc trừ $d_{\max}$) trước khi tính $a_k^t \propto n_k \exp(+\beta d_k)$ ($\beta > 0$) để tránh tràn số `inf`. *(Lưu ý: `FedCW` với $\beta > 0$ chỉ dùng ở pha khám phá dữ liệu sạch, tắt/chuyển hướng khi có outlier.)*

---

## Phase 3 — Trục `T3` & `T4`: Gradient Trước Huấn Luyện & Tối Ưu Hướng Cập Nhật (4 thuật toán)
> **Ưu tiên 3** — Cần tính full-batch gradient trước local SGD (`FedAAW`), lưu stateful momentum + Frank-Wolfe (`FedAWARE`), giải QP Pareto (`FedMGDA+`), hoặc tối ưu lặp vector trọng số trên server (`FedAWA`).

8. **`T3 / FedAAW`** *(Ưu tiên 2 — CHỌN)*
   - **Client (`task.py`, `client_app.py`):** Trước khi chạy local SGD ở mỗi round, tính 1 lượt full-batch gradient norm bình phương $\|\nabla F_k(w_{t,0})\|_2^2$ và gửi về Server dưới dạng 1 scalar.
   - **Server (`strategy.py`):** Duy trì state tích lũy $R_k^t$ **cập nhật theo số lần client $k$ thực sự tham gia**, tính $p_k^t = \frac{|D_k|}{|D|} + \beta \frac{1}{R_k^t + \varepsilon} - \gamma$ theo nghiệm KKT, cắt không âm `max(0, p_k^t)` và chuẩn hóa về tổng = 1.
9. **`T4 / FedAWARE`** *(Ưu tiên 1 — CHỌN)*
   - **Client (`client_app.py`):** Trả về pseudo-gradient $g_i^t = x^{t,0} - x^{t,K}$ (hoặc trọng số cuối round để server trừ $x^t$).
   - **Server (`strategy.py`):** Lưu bộ đệm momentum $m_i^t = (1-\alpha)m_i^{t-1} + \alpha g_i^t$ cho tất cả $N$ clients trên CPU RAM, dựng ma trận Gram $N \times N$ (hoặc $|S_t| \times |S_t|$) và giải $\min_{\lambda \in \Delta} \|\sum_i \lambda_i m_i^t\|_2^2$ bằng **Frank-Wolfe**, rồi cập nhật $x^{t+1} = x^t - \eta_g d^t$.
10. **`T4 / FedAWA`** *(Ưu tiên 3 — CHỌN)*
    - **Client (`client_app.py`):** Train cục bộ và gửi `state_dict` $\theta_k^t$.
    - **Server (`strategy.py`):** Stateless — tính client vectors $\tau_k^t = \theta_k^t - \theta_g^t$, khởi tạo $\lambda_k^0 = n_k / N$, tối ưu $\lambda^t$ trên simplex (qua Softmax parameterization) theo hàm mục tiêu alignment + regularization $1 - \cos(\sum \lambda_k \theta_k^t, \theta_g^t)$ của `FedAWA.pdf` (Eq. 1–3).
11. **`T4 / FedMGDA+`** *(Ưu tiên 8 — CHỌN CHUYÊN BIỆT)*
    - **Client (`client_app.py`):** Trả về pseudo-gradient $g_i = w^t - w_i^*$.
    - **Server (`strategy.py`):** Kiểm tra $\|g_i\|_2 < 10^{-12}$ trước khi chuẩn hóa đơn vị $\bar{g}_i = g_i / \|g_i\|_2$; dựng ma trận Gram $K \times K$ và giải QP $\min_{\lambda \in \Delta, \|\lambda - \lambda_0\|_\infty \le \epsilon} \|\sum_i \lambda_i \bar{g}_i\|_2^2$, sau đó cập nhật $w^{t+1} = w^t - \eta_t d_t$.
