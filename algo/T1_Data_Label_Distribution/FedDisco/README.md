---
tags: [federated-learning, label-skew, non-iid, flower, icml2023]
dataset: [cifar10]
framework: [pytorch, flwr]
---

# FedDisco: Federated Learning with Discrepancy-Aware Collaboration

> **Trạng thái:** ✅ Đã deploy code (`FedDisco + MOON`; đặt `moon-mu = 0.0` trong `pyproject.toml` khi benchmark weighting độc lập) | **Nhóm:** `T1_Data_Label_Distribution` (Trục 1 — Ưu tiên 5) | **Paper PDF:** `Algorithm/Algorithm-Federated Learning/FedDisco.pdf`

Triển khai thuật toán **FedDisco** kết hợp **MOON** trên nền tảng **Flower** (PyTorch) nhằm giải quyết thách thức không đồng nhất phân phối dữ liệu nhãn (Label Distribution Heterogeneity / Non-IID).

---

## 📄 Nguồn bài báo & Tài liệu tham khảo (Paper Reference)

- **Tên bài báo**: *FedDisco: Federated Learning with Discrepancy-Aware Collaboration*
- **Tác giả**: Rui Ye, Mingkai Xu, Jianyu Wang, Chenxin Xu, Siheng Chen, Yanfeng Wang
- **Hội nghị**: International Conference on Machine Learning (**ICML 2023**), PMLR 202:39879-39902
- **arXiv Link**: [https://arxiv.org/abs/2305.19229](https://arxiv.org/abs/2305.19229)
- **PDF**: [https://arxiv.org/pdf/2305.19229](https://arxiv.org/pdf/2305.19229) / [PMLR](https://proceedings.mlr.press/v202/ye23f/ye23f.pdf)

---

## 💡 Tổng quan thuật toán (Algorithm Overview)

- FedDisco:
    - Vấn đề đặt ra: FedAvg, FedProx hay MOON ở server đều gán trọng số dựa vào số lượng mẫu dữ liệu cục bộ: $w^{t+1}=\sum{p_k \cdot F_k(w)}$. Do đó khi dữ liệu phân bố không đồng đều trên các nhãn vẫn gây ra hiện tượng client drift.
    - FedDisco đề xuất tính độ lệch phân phối dữ liệu trên mỗi client $d_k$ và dựa vào $d_k$ cùng với số mẫu dữ liệu client để cập nhật trọng số global tại server.
    - Công thức định lượng độ lệch phân phối: $d_k = \Vert q_k - u \Vert_2 = \sqrt{\sum_{c=1}^{C} \left( q_{k,c} - \frac{1}{C} \right)^2}$
        - $q_{k,c}$ là tỷ lệ mẫu cục bộ của các lớp.
        - $\frac{1}{C}$ là phân phối mục tiêu toàn cục. Chỉ đúng khi dữ liệu ban đầu phân phối đều. Với các bài toán mà tập dữ liệu ban đầu không đều (như phân loại bệnh) thì phải tính lại tỉ lệ dữ liệu chuẩn.
        - Nhằm đảm bảo bảo mật dữ liệu, $d_k$ nên được tính ở client rồi mới gửi lên server.
    - Hàm mục tiêu toàn cục: $\min\limits_{t} \mathbb{E} \left[ \Vert \nabla F(w^{(t,0)}) \Vert^2 \right]$
    - $p_k \propto n_k - a \cdot d_k + b$
        - Trọng số tỷ lệ với tỷ lệ mẫu $n_k$, độ lệch phân phối $d_k$ và phần bù $b$.
        - Với client nhiều dữ liệu hơn thì được ưu tiên hơn; với độ lệch lớn → trừ đi, giảm độ ưu tiên.
    - Tính trọng số mới (Tại server): $p_k = \frac{\text{ReLU}(n_k - a \cdot d_k + b)}{\sum_{m \in S_i} \text{ReLU}(n_m - a \cdot d_m + b)}$
        - Client gửi $d_k$, $w_{local}$ và $n_k$.
        - $a > 0$: hệ số phạt đối với độ lệch; $b$: offset điều chỉnh nền trọng số.
    - Kết quả implement: Với 2 node, accuracy đạt 72%.

---

## 📁 Cấu trúc thư mục

```text
FedDisco/
├── pyproject.toml        # Cấu hình siêu tham số và phụ thuộc dự án Flower
├── README.md             # Tài liệu hướng dẫn và nguồn bài báo
└── source/
    ├── __init__.py       # Package init
    ├── strategy.py       # Chiến lược Server FedDisco tổng hợp trọng số Discrepancy-aware
    ├── client_app.py     # Huấn luyện cục bộ tại Client (tích hợp MOON loss & tính discrepancy)
    ├── server_app.py     # Khởi tạo ServerApp và cấu hình FedDisco Strategy
    └── task.py           # Kiến trúc mạng CNN (Backbone + Projection Head), data loader, Dirichlet partitioner
```

---

## 🚀 Hướng dẫn cài đặt & Chạy thực nghiệm

```bash
pip install -r requirements.txt
cd algo/T1_Data_Label_Distribution/FedDisco
flwr run .
```

### Cấu hình siêu tham số (`pyproject.toml`)
- `num-server-rounds`: `15`
- `fraction-evaluate`: `0.5`
- `learning-rate`: `0.01`
- `batch-size`: `32`
- `local-epochs`: `2`
- `disco-a`: `0.5`
- `disco-b`: `0.1`
- `moon-mu`: `1.0`
- `temperature`: `0.5`
