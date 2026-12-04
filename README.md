# Son_Doanh — Federated Learning Signal-Space Benchmark Suite

Kho lưu trữ triển khai và chẩn đoán thực nghiệm **12 thuật toán tổng hợp được chọn** (theo phân loại **6 không gian tín hiệu** trong [final-algorithm.html](./final-algorithm.html)) cùng **5 đường cơ sở (Baseline)** trên nền tảng **Flower (`flwr`) + PyTorch**.

## 1. Cấu trúc Repository (6 Trục Tín hiệu + Baseline)

```text
FL/
├── pyproject.toml                       # Gói dùng chung fl-common (common/)
├── requirements.txt                     # Thư viện Python cần thiết
├── final-algorithm.html                 # Báo cáo chọn lọc & phân loại 12 thuật toán + 12 kịch bản
├── README.md                            # Tổng quan dự án & hướng dẫn chạy
├── ALGORITHMS_STATUS.md                 # Bảng theo dõi 12 thuật toán chọn + 5 Baseline
├── DEPLOYMENT_PLAN.md                   # Lộ trình code 11 thuật toán còn lại + lưu ý kỹ thuật
├── EXPERIMENT_PLAN.md                   # Kế hoạch thử nghiệm 12 kịch bản (S1–S7, M1–M5) & 12 cảm biến
├── HYPERPARAMS_AND_MODELS.md            # Tổng hợp siêu tham số & kiến trúc mạng cho 17 thuật toán
├── FL_Problems.md                       # Ghi chú trực quan về Non-IID trong FL
├── common/                              # Thư viện dùng chung (model, data partition, training, base strategy)
│   ├── __init__.py
│   ├── models.py                        # SimpleCNN, ContrastiveCNN, SplitLayerCNN
│   ├── data.py                          # CIFAR-10 Dirichlet Non-IID partitioner & label/entropy utils
│   ├── training.py                      # train_ce, test_model, state_dict & gradient helpers
│   ├── strategy_base.py                 # WeightedFedAvg & StatefulGlobalStrategy base classes
│   └── app_utils.py                     # Shared ClientApp & ServerApp Flower helpers
└── algo/
    ├── Baseline/                        # 5 đường cơ sở: fedavg, FedAdp, fedprox, SCAFFOLD, MOON
    ├── T1_Data_Label_Distribution/      # Trục 1 — Dữ liệu & Phân phối Nhãn (FedDisco, FedImp, FedLA)
    ├── T2_Loss_Based/                   # Trục 2 — Hàm mất mát (FedGBE, FedA2W)
    ├── T3_Pre_Update_Gradient/          # Trục 3 — Gradient Trước Huấn luyện (FedAAW)
    ├── T4_Update_Gradient_Alignment/    # Trục 4 — Độ dời & Gradient Sau SGD (FedAWARE, FedAWA, FedMGDA+)
    ├── T5_Parameter_Cloud/              # Trục 5 — Đám mây Tham số (RegSimAgg, FedCW)
    └── T6_Last_Layer_Geometry/          # Trục 6 — Hình học Lớp Phân loại Cuối (ShapFed-WA)
```

Mỗi thư mục thuật toán tuân theo cấu trúc chuẩn Flower Next-Gen API:

```text
<AlgoName>/
├── pyproject.toml        # Entrypoint source.server_app:app & source.client_app:app
├── README.md             # Trạng thái, phân loại trục tín hiệu & công thức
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

# 2. Chạy một thuật toán đã deploy
cd algo/T1_Data_Label_Distribution/FedDisco
flwr run .
```

Xem chi tiết trạng thái tại [ALGORITHMS_STATUS.md](./ALGORITHMS_STATUS.md), siêu tham số & kiến trúc tại [HYPERPARAMS_AND_MODELS.md](./HYPERPARAMS_AND_MODELS.md), lộ trình code tại [DEPLOYMENT_PLAN.md](./DEPLOYMENT_PLAN.md) và kế hoạch thực nghiệm tại [EXPERIMENT_PLAN.md](./EXPERIMENT_PLAN.md).
