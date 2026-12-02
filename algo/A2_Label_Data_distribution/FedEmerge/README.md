# FedEmerge: An Entropy-Guided Federated Learning Method

> **Trạng thái:** 🚧 Scaffolded (Chưa deploy code) | **Nhóm:** `A2_Label_Data_distribution` | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/FedEmerge.pdf`

> **Nguồn tham khảo:** *FedEmerge: An Entropy-Guided Federated Learning Method for Sensor Networks and Edge Intelligence* (Koffka Khan, *Sensors* 2025, 25, 3728).

---

## 1. Ý tưởng cốt lõi & Vấn đề giải quyết

Trong mạng cảm biến và môi trường Non-IID, các client có dữ liệu đơn điệu (chỉ 1–2 nhãn) thường kéo mô hình toàn cục lệch về phân phối cục bộ nếu chỉ gán trọng số theo số lượng mẫu $n_i$ (FedAvg). **FedEmerge** định lượng độ đa dạng dữ liệu của mỗi client bằng **Shannon Entropy** của phân phối nhãn cục bộ và ưu tiên các client có entropy cao hơn để thúc đẩy mô hình toàn cục khái quát hóa tốt hơn (emergent collective learning), đồng thời chứng minh hội tụ tuyến tính dưới điều kiện Polyak–Łojasiewicz (PL).

---

## 2. Công thức & Các bước thực hiện

### Bước 1 — Tính Entropy phân phối nhãn tại Client $i$
Với phân phối nhãn thực nghiệm $P_i(y)$ trên $C$ lớp:

$$
H_i = -\sum_{c=1}^{C} P_i(y=c)\log P_i(y=c)
$$

### Bước 2 — Gán trọng số theo Entropy tại Server
Tại vòng $t$ với tập client tham gia $S_t$ (dùng sàn nhỏ $\epsilon > 0$ để tránh loại bỏ hoàn toàn client chỉ có 1 lớp):

$$
p_{i,t} = \frac{H_i + \epsilon}{\sum_{j \in S_t} (H_j + \epsilon)}
$$

*(Các biến thể scaling trong bài báo: linear $p_{i,t} \propto H_i$, log-scaled $p_{i,t} \propto \log(H_i + \epsilon)$, softmax $p_{i,t} \propto \exp(\beta H_i)$, hoặc hybrid $p_i \propto n_i^\alpha (H_i + \epsilon)^\beta$.)*

### Bước 3 — Tổng hợp mô hình toàn cục

$$
w_{t+1} = \sum_{i \in S_t} p_{i,t} w_{i,t+1}
$$

---

## 3. Cấu trúc triển khai (`source/`)

```text
FedEmerge/
├── pyproject.toml
├── README.md
└── source/
    ├── __init__.py
    ├── client_app.py     # TODO: Gửi H_i tính từ nhãn cục bộ (chỉ 1 giá trị vô hướng)
    ├── server_app.py
    ├── strategy.py       # TODO: Chuẩn hóa trọng số theo entropy (linear/log/softmax)
    └── task.py
```
