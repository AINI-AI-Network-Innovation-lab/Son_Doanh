# FedWAvg: Weighted Averaging Aggregation for Federated Adversarial Training

> **Trạng thái:** 🚧 Scaffolded (Chưa deploy code) | **Nhóm:** `A4_Update_gradient_model_conflict` | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/FedWAvg1.pdf`

> **Nguồn tham khảo:** *Federated Adversarial Training with Transformers* (Ahmed Aldahdooh, Wassim Hamidouche, & Olivier Déforges, *Journal of Computational and Cognitive Engineering* / arXiv:2206.02131v2, 2026).  
> *(Lưu ý: Tài liệu cũ về bài báo Hong et al., 2022 – Example Forgetting Events đã được thay thế để khớp với file `FedWAvg1.pdf` trong thư mục `Algorithm/`.)*

---

## 1. Ý tưởng cốt lõi & Vấn đề giải quyết

Trong **Federated Adversarial Training (FAT)** trên dữ liệu **Non-IID (label skew)**, hai cơ chế cộng hưởng làm trầm trọng hiện tượng **client drift**:
1. **Classification head (lớp cuối)** là nơi tập trung độ lệch do phân phối nhãn không đồng nhất.
2. **Adversarial training (PGD)** tạo mẫu đối nghịch dựa trên ranh giới quyết định cục bộ bị lệch của chính client đó, làm độ lệch ở lớp cuối càng khuếch đại qua các vòng.

Trong khi các phương pháp như FedProx, FedGate hay SCAFFOLD làm giảm độ chính xác bền vững (robust accuracy) trên ViT và tốn gấp đôi băng thông/trạng thái client, **FedWAvg** giữ nguyên quy trình train ở client và thực hiện gán trọng số tổng hợp hoàn toàn tại Server dựa trên **cosine similarity của lớp cuối (classification head)** giữa mô hình client và mô hình toàn cục.

---

## 2. Công thức & Các bước thực hiện

### Bước 1 — Huấn luyện đối nghịch tại Client (FAT / PGD)
Mỗi client $k$ nhận mô hình toàn cục $\theta_t$, thay thế tỷ lệ $r$ mẫu sạch trong mỗi batch bằng mẫu đối nghịch sinh qua $s$-step PGD ($A_{s,\varepsilon,\alpha}$), sau đó cập nhật SGD và gửi $\theta_{t+1}^k$ lên Server.

### Bước 2 — Tính Cosine Similarity trên lớp cuối tại Server
Ký hiệu $g$ là tham số lớp cuối (classification head) của mô hình toàn cục và $l_k$ là tham số lớp cuối của client $k$. Server tính:

$$
c_k = \frac{g \cdot l_k}{\|g\|_2 \|l_k\|_2}
$$

### Bước 3 — Chuẩn hóa Softmax với hệ số tỷ lệ $q$ & Tổng hợp
Trọng số tổng hợp của client $k$ là phân phối Gibbs/softmax trên $c_k$:

$$
w_k = \frac{\exp(q c_k)}{\sum_{j=1}^K \exp(q c_j)}, \qquad \theta_{t+1} = \sum_{k=1}^K w_k \theta_{t+1}^k
$$

- Khi $q \to 0$: trở về trung bình đều (FedAvg với kích thước tập bằng nhau).
- Khi $q > 0$ (ví dụ $q = 1$ hoặc $q = 10$ khi Non-IID nặng): ưu tiên các client có hướng lớp cuối tương đồng với mô hình toàn cục, giúp co cụm độ lệch hướng (directional drift contraction).

---

## 3. Cấu trúc triển khai (`source/`)

```text
FedWAvg/
├── pyproject.toml
├── README.md
└── source/
    ├── __init__.py
    ├── client_app.py     # TODO: Hỗ trợ PGD adversarial training trên batch tỷ lệ adv-ratio
    ├── server_app.py
    ├── strategy.py       # TODO: Tính cosine similarity lớp cuối + softmax(q * c_k)
    └── task.py
```

```bash
cd algo/A4_Update_gradient_model_conflict/FedWAvg
flwr run .
```
