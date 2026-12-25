# FedAWARE: Federated Adaptive Weighted Aggregator

> **Trạng thái:** ✅ Đã deploy code | **Phân loại:** `T4_Update_Gradient_Alignment` (Trục 4 — Ưu tiên 1 (CHỌN)) | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/FedAWARE.pdf`

> **Nguồn tham khảo:** *On the Power of Adaptive Weighted Aggregation in Heterogeneous Federated Learning and Beyond* (Dun Zeng, Zenglin Xu, Shiyu Liu, Yu Pan, Qifan Wang, & Xiaoying Tang, 2024, arXiv:2310.02702v4).

---

## 1. Ý tưởng cốt lõi & Vấn đề giải quyết

Thay vì dùng trọng số heuristic cố định theo số mẫu, **FedAWARE** phân tích động lực đồng thuận client (**Client Consensus Dynamics**) và **Local Update Diversity (LUD)**. Để xử lý tham gia một phần (partial client participation) và giảm phương sai cập nhật, FedAWARE duy trì moving-averaged local updates ở server và giải bài toán cực tiểu chuẩn vector tổng hợp trong bao lồi bằng thuật toán **Frank-Wolfe**.

---

## 2. Công thức & Các bước thực hiện

1. **Client Update:** Client $i \in S^t$ train $K$ bước từ $x^t$ và gửi pseudo-gradient $g_i^t = x^{t,0} - x^{t,K}$.
2. **Server Momentum (Moving-averaged local updates):**

$$
m_i^t = \begin{cases}
(1 - \alpha) m_i^{t-1} + \alpha g_i^t, & \text{nếu } i \in S^t \\
m_i^{t-1}, & \text{nếu } i \notin S^t
\end{cases}
$$

3. **Tối ưu trọng số tổng hợp (Minimum-norm in convex hull via Frank-Wolfe):**

$$
\boldsymbol{\lambda}^t = \arg\min_{\boldsymbol{\lambda}} \left\{ \left\| \sum_{i=1}^{N} \lambda_i m_i^t \right\|_2^2 \;\middle|\; \sum_{i=1}^{N} \lambda_i = 1,\; \lambda_i \ge 0 \;\forall i \right\}
$$

4. **Cập nhật mô hình toàn cục:**

$$
d^t = \sum_{i=1}^{N} \lambda_i^t m_i^t, \qquad x^{t+1} = x^t - \eta_g d^t
$$

---

## 3. Cấu trúc triển khai (`source/`)

```text
FedAWARE/
├── pyproject.toml
├── README.md
└── source/
    ├── __init__.py
    ├── client_app.py     # TODO: Gửi local update g_i^t = x^t - x_i^{t,K}
    ├── server_app.py
    ├── strategy.py       # TODO: Lưu momentum m_i^t cho N clients + giải QP bằng Frank-Wolfe
    └── task.py
```
