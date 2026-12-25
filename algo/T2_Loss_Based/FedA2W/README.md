# FedA2W: Adaptive Aggregation with Weighted Loss Proximity

> **Trạng thái:** ✅ Đã deploy code | **Phân loại:** `T2_Loss_Based` (Trục 2 — Ưu tiên 11 (CHỌN — CHUYÊN BIỆT)) | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/FedA2W.pdf`

> **Nguồn tham khảo:** *FedA2W: adaptive aggregation with weighted loss proximity for non-IID federated learning* (Sushant Jain, Sumukh Gupta, Amit Pundir, Sanjeev Singh, & Geetika Jain Saxena, *Neural Computing and Applications* 38:561, 2026).

---

## 1. Ý tưởng cốt lõi & Vấn đề giải quyết

Các phương pháp công bằng dựa trên loss (như q-FFL) thường khuếch đại quá mức các client có loss cực cao, làm mô hình toàn cục bị lệch bởi các client ngoại lai (outliers). **FedA2W** quan sát phân phối local training loss của tất cả client tham gia mỗi vòng, xác định **giá trị trung tâm ($cv$)** theo độ lệch (skewness) của phân phối loss, sau đó giảm dần theo hàm mũ đóng góp của các client ở hai đầu cực đoan (quá thấp hoặc quá cao) để ưu tiên các client có loss gần giá trị trung tâm — giúp giảm phương sai accuracy giữa các client.

---

## 2. Công thức & Các bước thực hiện

Cho tập local training losses $L = \{l_1, l_2, \dots, l_N\}$ do các client gửi về:

1. **Tính độ lệch phân phối ($sk = \text{Skewness}(L)$) và chọn giá trị trung tâm $cv$:**

$$
cv = \begin{cases}
\frac{1}{N}\sum_{n=1}^{N} l_n, & \text{nếu } |sk| < 1 \\
\text{median}(l_1, \dots, l_N), & \text{nếu } |sk| \ge 1
\end{cases}
$$

2. **Tính khoảng cách tới giá trị trung tâm & Suy giảm mũ với push factor $pf$ ($pf = 1$):**

$$
d_i = \|l_i - cv\|_2, \qquad w_i = \exp(-pf \cdot d_i), \qquad W_i = \frac{w_i}{\sum_{j=1}^N w_j}
$$

3. **Tổng hợp tham số toàn cục:**

$$
G_{\text{parameters}} = \sum_{i=1}^{N} W_i \cdot C_i
$$

---

## 3. Cấu trúc triển khai (`source/`)

```text
FedA2W/
├── pyproject.toml
├── README.md
└── source/
    ├── __init__.py
    ├── client_app.py     # TODO: Trả về local training loss l_i sau mỗi round
    ├── server_app.py
    ├── strategy.py       # TODO: Tính skewness, cv (mean/median), khoảng cách và exp(-pf * d_i)
    └── task.py
```
