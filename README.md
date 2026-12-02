# Son_Doanh — Federated Learning Benchmark & Aggregation Suite

Kho lưu trữ triển khai và so sánh các thuật toán **Federated Learning (FL)** cho bài toán dữ liệu **Non-IID** trên nền tảng **Flower (`flwr`) + PyTorch**.

## 1. Cấu trúc Repository

```text
FL/
├── pyproject.toml                   # Gói dùng chung fl-common (common/)
├── requirements.txt                 # Thư viện Python cần thiết
├── README.md                        # Tổng quan dự án & hướng dẫn chạy
├── ALGORITHMS_STATUS.md             # Bảng theo dõi trạng thái 24 thuật toán + Baseline
├── DEPLOYMENT_PLAN.md               # Kế hoạch chi tiết triển khai 21 thuật toán còn lại
├── FL_Problems.md                   # Ghi chú trực quan về vấn đề Non-IID trong FL
├── common/                          # Thư viện dùng chung (model, data partition, training, base strategy)
│   ├── __init__.py
│   ├── models.py                    # SimpleCNN, ContrastiveCNN, SplitLayerCNN
│   ├── data.py                      # CIFAR-10 Dirichlet Non-IID partitioner & label/entropy utils
│   ├── training.py                  # train_ce, test_model, state_dict helpers
│   └── strategy_base.py             # WeightedFedAvg base strategy
├── Algorithm/                       # (Local only, .gitignored) Chứa 24 bài báo PDF tham khảo
└── algo/
    ├── Baseline/                    # 4 thuật toán chuẩn so sánh: fedavg, fedprox, MOON, SCAFFOLD
    ├── A2_Label_Data_distribution/  # Nhóm xử lý lệch phân phối nhãn / dữ liệu (5 thuật toán)
    ├── A3_Local_Model_Quality/      # Nhóm đánh giá chất lượng mô hình / loss cục bộ (5 thuật toán)
    ├── A4_Update_gradient_model_conflict/ # Nhóm giải quyết xung đột gradient / tham số (10 thuật toán)
    └── A5_Contribution_Learned_Server_data/ # Nhóm đánh giá đóng góp / học trọng số server / RL (4 thuật toán)
```

Mỗi thư mục thuật toán đều tuân theo cấu trúc chuẩn Flower Next-Gen API:

```text
<AlgoName>/
├── pyproject.toml        # Định nghĩa entrypoint source.server_app:app & source.client_app:app
├── README.md             # Trạng thái, tóm tắt lý thuyết & công thức từ paper
└── source/
    ├── __init__.py
    ├── client_app.py     # Flower ClientApp (@app.train, @app.evaluate)
    ├── server_app.py     # Flower ServerApp (@app.main, global_evaluate)
    ├── strategy.py       # Chiến lược tổng hợp tùy biến trên Server
    └── task.py           # Model, DataLoader & hàm huấn luyện cục bộ
```

## 2. Cài đặt & Chạy mô phỏng

```bash
# 1. Cài đặt gói dùng chung common/ (editable) tại thư mục gốc repo
pip install -e .

# 2. Di chuyển vào thư mục thuật toán đã deploy và chạy Flower simulation
cd algo/A4_Update_gradient_model_conflict/FedAdp
flwr run .
```

Xem chi tiết trạng thái từng thuật toán tại [ALGORITHMS_STATUS.md](./ALGORITHMS_STATUS.md) và lộ trình code tiếp theo tại [DEPLOYMENT_PLAN.md](./DEPLOYMENT_PLAN.md).
