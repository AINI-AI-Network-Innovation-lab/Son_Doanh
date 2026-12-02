---
tags: [federated-learning, label-skew, entropy, scaffold, flower]
dataset: [cifar10]
framework: [pytorch, flwr]
---

# FedEntropy: Efficient Device Grouping for Federated Learning using Maximum Entropy Judgment

> **Trạng thái:** ✅ Đã deploy code (`FedEntropy + SCAFFOLD`) | **Nhóm:** `A2_Label_Data_distribution` | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/FedEntropy.pdf`

Triển khai thuật toán **FedEntropy** (kết hợp **SCAFFOLD** control variates) trên nền tảng **Flower** (PyTorch) nhằm giải quyết dữ liệu Non-IID lệch phân phối nhãn.

---

## 💡 Tổng quan thuật toán (Algorithm Overview)

- **FedEntropy / Performance**
    - **FedEntropy**
        - Entropy thể hiện độ hỗn loạn/phân tán của dữ liệu giữa các lớp:
            - $H_k = -\sum_{c=1}^C p_{k,c} \log{p_{k,c}}$ với $p_{k,c}$ là tỷ lệ mẫu thuộc lớp $c$ tại client $k$.
            - Entropy càng cao thì phân phối càng cân bằng.
            - $H_k^{norm} = \frac{H_k}{\log{C}}$ với $C$ là tổng số lớp của bài toán ($H_k^{norm} \in [0, 1]$).
        - Cập nhật trọng số server-side:
            - $\alpha_k^{\text{Entropy}} = \frac{H_k^{\text{norm}} n_k}{\sum_{j=1}^K H_j^{\text{norm}} n_j}$: Cân bằng giữa độ phân tán dữ liệu và số mẫu của client.
            - $w_{t+1} = \sum_{k=1}^K \alpha_k^{\text{Entropy}} w_{k, t+1}$
        - Kết hợp **Maximum Entropy Judgment (MEJ)** để lọc tập client tối đa hóa entropy nhóm.
    - **FedPerformance**: Dùng training loss $\mathcal{L}_k$ để đánh giá hiệu suất: $P_k = 1 - \frac{\mathcal{L}_k}{\sum_{j=1}^K \mathcal{L}_j + \epsilon}$, nhưng với Non-IID chỉ đánh giá trên tập local nên hiệu quả tương đương FedAvg.
    - **FedEntropyPerformance**: Hybrid $\alpha_k^{E+P} = \frac{P_k H_k^{\text{norm}} n_k}{\sum_j P_j H_j^{\text{norm}} n_j}$ (chỉ lệch ~0.3% so với FedEntropy).
    - **Kết luận**: Nên dùng FedEntropy vì hiệu quả đủ tốt và không mất thêm chi phí truyền thông cho loss.

---

## 📁 Cấu trúc thư mục

```text
FedEntropy/
├── pyproject.toml        # Cấu hình Flower app & siêu tham số
├── README.md             # Tài liệu thuật toán & hướng dẫn chạy
└── source/
    ├── __init__.py
    ├── strategy.py       # Chiến lược ScaffoldFedEntropy (MEJ filter + Entropy weights + SCAFFOLD)
    ├── client_app.py     # Huấn luyện SCAFFOLD & tính soft_labels / local_entropy
    ├── server_app.py     # Khởi tạo ServerApp & global evaluation
    └── task.py           # CNN, Dirichlet partitioner, control variates & training loop
```

---

## 🚀 Chạy mô phỏng (Simulation)

```bash
cd algo/A2_Label_Data_distribution/FedEntropy
flwr run .
```

### Cấu hình siêu tham số (`pyproject.toml`)
- `num-server-rounds`: `15`
- `fraction-evaluate`: `0.5`
- `learning-rate`: `0.01`
- `batch-size`: `32`
- `local-epochs`: `2`
- `server-lr`: `1.0`
- `entropy-gamma`: `1.0`
- `use-mej-filter`: `true`
