# FedMGDA+: Federated Learning meets Multi-objective Optimization

> **Trạng thái:** ✅ Đã deploy code | **Phân loại:** `T4_Update_Gradient_Alignment` (Trục 4 — Ưu tiên 8 (CHỌN — CHUYÊN BIỆT)) | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/FedMGDA+.pdf`

> **Nguồn tham khảo:** *FedMGDA+: Federated Learning meets Multi-objective Optimization* (Zeou Hu, Kiarash Shaloudegi, Guojun Zhang, & Yaoliang Yu, 2020, arXiv:2006.11489v1).

---

## 1. Ý tưởng cốt lõi & Vấn đề giải quyết

**FedMGDA+** mô hình hóa học liên kết như bài toán tối ưu hóa đa mục tiêu (**Multi-objective Minimization - MoM**), tìm hướng giảm chung cho tất cả client tham gia nhằm hội tụ về điểm dừng Pareto (Pareto-stationary), đồng thời **chuẩn hóa gradient** của từng client và ràng buộc trọng số quanh $\boldsymbol{\lambda}_0$ để đảm bảo công bằng và chống tấn công phóng đại loss/gradient.

---

## 2. Công thức & Các bước thực hiện

1. **Client Update:** Mỗi client $i \in I_t$ cập nhật cục bộ và gửi pseudo-gradient $g_i = w^t - w_i^*$.
2. **Chuẩn hóa cập nhật (Gradient Normalization):**

$$
\bar{g}_i = \frac{g_i}{\|g_i\|_2}
$$

3. **Tìm trọng số tổ hợp lồi cân bằng hiệu năng & công bằng:**

$$
\boldsymbol{\lambda}^* = \arg\min_{\boldsymbol{\lambda} \in \Delta,\; \|\boldsymbol{\lambda} - \boldsymbol{\lambda}_0\|_\infty \le \epsilon} \left\| \sum_{i \in I_t} \lambda_i \bar{g}_i \right\|_2^2
$$

- Khi $\epsilon = 0$: trở về hướng chuẩn hóa của $\boldsymbol{\lambda}_0$ (FedAvg-n).
- Khi $\epsilon = 1$: tối ưu MGDA thuần túy vì công bằng tối đa.
- Với $0 < \epsilon < 1$: cân bằng giữa hiệu năng trung bình và công bằng/chống nhiễu.

4. **Cập nhật mô hình toàn cục:**

$$
d_t = \sum_{i \in I_t} \lambda_i^* \bar{g}_i, \qquad w_{t+1} = w_t - \eta_t d_t
$$

---

## 3. Cấu trúc triển khai (`source/`)

```text
FedMGDA+/
├── pyproject.toml
├── README.md
└── source/
    ├── __init__.py
    ├── client_app.py     # TODO: Gửi g_i = w_t - w_i^*
    ├── server_app.py
    ├── strategy.py       # TODO: Chuẩn hóa g_bar_i và giải QP với ràng buộc ||lambda - lambda_0||_inf <= eps
    └── task.py
```
