# Son_Doanh - Federated Learning Signal-Space Benchmark

Repo cài đặt và đánh giá thực nghiệm 12 thuật toán gộp mô hình trong Học liên kết (phân nhóm theo 6 không gian tín hiệu trong [final-algorithm.html](./final-algorithm.html)) cùng 5 thuật toán đối chứng (Baseline) trên nền Flower (`flwr`) và PyTorch.

---

## 1. Cấu trúc thư mục

```text
FL/
├── README.md                            # Tổng quan cấu trúc repo và hướng dẫn chạy
├── requirements.txt                     # Danh sách thư viện Python cần cài đặt
├── final-algorithm.html                 # Tài liệu phân loại 12 thuật toán và 12 kịch bản
├── docs/                                # Tài liệu kỹ thuật và kế hoạch thực nghiệm
│   ├── bao_cao_tin_hieu_rieng_tu_llm.md # Kiểm toán Y cũ, đặc tả 15 tín hiệu client riêng tư (t=0) và validation 550 mẫu
│   ├── llm_prep_implementation.md       # Phương pháp cài đặt pha chuẩn bị 550 mẫu và tối ưu Vòng 1 / GPU
│   ├── dynamic_round_partitioning_plan.md # Thiết kế 11 hàm chia và 5 hàm biến đổi dữ liệu theo hợp đồng thống nhất
│   ├── hyperparams&config.md            # Cấu trúc mạng ResNet18CIFAR và thông số các thuật toán
│   ├── experiment_plan.md               # Kế hoạch thử nghiệm kịch bản và tương quan dữ liệu - tín hiệu
│   └── FL_Problems.md                   # Ghi chú trực quan về mặt loss dưới dữ liệu Non-IID
├── result/                              # Kết quả chạy benchmark trên CIFAR-10
│   ├── llm_ClientSignals_All12_550.jsonl        # Tập dữ liệu 550 mẫu hợp nhất [X_signals (15x10) | A_mean (12 thuật toán)]
│   ├── llm_ClientSignals_All12_550_summary.json # Bảng xếp hạng 12 thuật toán và kiểm tra toàn vẹn trên 550 mẫu
│   ├── signal_validation_550.json               # Kết quả kiểm chứng bất biến hoán vị, độ nhạy DP và dự đoán A_mean
│   ├── result.txt                       # Bảng xếp hạng và phân tích kết quả giữa các chế độ Non-IID
│   ├── summary.csv                      # Bảng tóm tắt lần chạy Colab GPU (ResNet18, alpha = 0.01)
│   ├── results.json                     # Log chi tiết từng vòng của lần chạy Colab GPU
│   └── summary_simplecnn_alpha0.5.csv   # Bảng tóm tắt lần chạy đối chứng (SimpleCNN, alpha = 0.5)
├── common/                              # Thư viện dùng chung cho các thuật toán
│   ├── dynamic_data/                    # 11 hàm chia (partitioners) + 5 hàm biến đổi (transforms) + hợp đồng validate
│   ├── models.py                        # Định nghĩa mạng: SimpleCNN, SplitLayerCNN, ResNet20, ResNet18CIFAR
│   ├── data.py                          # Tải CIFAR-10 tĩnh/động, chia Dirichlet Non-IID, nạp sẵn tensor lên RAM
│   ├── training.py                      # Vòng lặp train/test, tách BatchNorm và tính khoảng cách state_dict
│   ├── strategy_base.py                 # Lớp nền WeightedFedAvg và StatefulGlobalStrategy cho server
│   └── app_utils.py                     # Hàm tạo nhanh ClientApp và ServerApp dùng chung
├── llm_selector/                        # Bộ trích xuất tín hiệu riêng tư t=0 và chọn 12 thuật toán (T1..T6) bằng LLM
│   ├── algo_catalog.py                  # Danh mục 12 thuật toán (1..6 nhóm T1-T3, 7..12 nhóm T4-T6) và lưới 55 combo
│   ├── client_signals.py                # Trích xuất 15 tín hiệu dữ liệu cục bộ bảo đảm riêng tư tại t=0 (GPU/CPU)
│   ├── signal_extractor.py              # Trình nạp tensor nhanh và trích xuất ma trận Vòng 1 đối chứng
│   ├── fast_ops.py                      # Nhân huấn luyện/đánh giá CUDA AMP không đồng bộ .item() từng batch
│   ├── prep_runner.py                   # Runner đa worker GPU + CUDA MPS cho nhóm T1-T2-T3
│   ├── t456_runner.py                   # Runner khớp hạt giống gốc cho nhóm T4-T5-T6 và gộp vector A_mean 12 chiều
│   ├── merger.py                        # Tiện ích nạp và gộp các file JSONL theo session
│   └── prompt_builder.py                # Sinh System Prompt + Context JSON từ X_signals cho đủ 12 thuật toán
├── experiments/
│   ├── extract_client_signals_550.py    # CLI trích xuất nhanh 15 tín hiệu riêng tư t=0 cho 550 mẫu (không cần hội tụ)
│   ├── merge_final_llm_dataset.py       # CLI hợp nhất T123-json + all12_550.jsonl + X_signals thành 1 file chuẩn
│   ├── validate_client_signals.py       # Kiểm chứng bất biến hoán vị, độ nhạy DP, ANOVA F và dự đoán A_mean 12 chiều
│   ├── build_llm_prompt.py              # CLI xuất System Prompt + Context JSON từ bộ dữ liệu 550 mẫu hợp nhất
│   ├── run_prep_phase.py                # CLI chạy Pha hội tụ nhóm T1-T2-T3 (chia theo 5 session)
│   ├── run_t456_phase.py                # CLI chạy Pha hội tụ nhóm T4-T5-T6 khớp seed với T1-T2-T3
│   ├── colab_sessions/                  # Các notebook Google Colab G4/A100 và Kaggle T4x2
│   ├── run_2tbedu15m_cifar10.py         # Script chạy benchmark nhiều thuật toán trên cùng phân hoạch CIFAR-10
│   └── colab_2tbedu15m_cifar10.ipynb    # Notebook chạy benchmark trên GPU Google Colab
└── algo/
    ├── Baseline/                        # 5 baseline: fedavg, FedAdp, fedprox, SCAFFOLD, MOON
    ├── T1_Data_Label_Distribution/      # Trục 1 - Phân phối nhãn và cỡ mẫu (FedDisco, FedImp, FedLA)
    ├── T2_Loss_Based/                   # Trục 2 - Tín hiệu hàm mất mát (FedGBE, FedA2W)
    ├── T3_Pre_Update_Gradient/          # Trục 3 - Gradient trước huấn luyện cục bộ (FedAAW)
    ├── T4_Update_Gradient_Alignment/    # Trục 4 - Độ dời và căn chỉnh gradient sau SGD (FedAWARE, FedAWA, FedMGDA+)
    ├── T5_Parameter_Cloud/              # Trục 5 - Hình học đám mây tham số (RegSimAgg, FedCW)
    └── T6_Last_Layer_Geometry/          # Trục 6 - Hình học lớp phân loại cuối (ShapFed-WA)
```

---

## 2. Vai trò các file trong mỗi thuật toán (`algo/<Nhóm>/<Tên>/source/`)

Mỗi thuật toán là một ứng dụng Flower độc lập gồm `pyproject.toml` riêng và thư mục `source/`:
- `client_app.py`: đăng ký `@app.train()` và `@app.evaluate()` trên `ClientApp`, nhận message và nạp trọng số từ server, gọi `task.py` để huấn luyện hoặc đánh giá cục bộ, tính thêm tín hiệu riêng của client rồi đóng gói vào `ArrayRecord` + `MetricRecord` gửi về server.
- `server_app.py`: đọc cấu hình siêu tham số từ `pyproject.toml` của thuật toán đó, khởi tạo mô hình toàn cục và đối tượng `strategy`, gắn hàm đánh giá trung tâm rồi chạy vòng lặp liên kết qua `strategy.start()`.
- `strategy.py`: định nghĩa cách chọn client tham gia vòng `t`, phát mô hình xuống client, nhận phản hồi và tính trọng số gộp theo công thức riêng của từng thuật toán.
- `task.py`: định nghĩa kiến trúc mạng và hành vi nạp dữ liệu, huấn luyện cục bộ tại mỗi client.

---

## 3. Hướng dẫn chạy

### Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### Chạy benchmark tổng hợp trên GPU (`ResNet18CIFAR`)

```bash
python experiments/run_2tbedu15m_cifar10.py \
  --model resnet18 \
  --rounds 60 \
  --local-epochs 3 \
  --batch-size 64 \
  --lr 0.05 \
  --lr-schedule cosine \
  --weight-decay 5e-4 \
  --augment \
  --alpha 0.5
```

Để chạy trên Google Colab GPU, mở trực tiếp file [experiments/colab_2tbedu15m_cifar10.ipynb](./experiments/colab_2tbedu15m_cifar10.ipynb).

### Trích xuất tín hiệu riêng tư `t = 0`, hợp nhất 550 mẫu 12 thuật toán và sinh Prompt LLM

```bash
# 1. Trích xuất 15 tín hiệu cục bộ riêng tư cho đủ 550 mẫu và hợp nhất với kết quả hội tụ T1..T6
python experiments/extract_client_signals_550.py \
  --device auto \
  --output result/client_signals_550.jsonl \
  --merge-accuracies \
  --t123-dir T123-json \
  --all12-file all12_550.jsonl \
  --merged-output result/llm_ClientSignals_All12_550.jsonl

# 2. Sinh System Prompt + Context JSON từ tín hiệu riêng tư để chọn trong 12 thuật toán (T1..T6)
python experiments/build_llm_prompt.py \
  --dataset result/llm_ClientSignals_All12_550.jsonl \
  --query-partition majority_skew \
  --query-transform rotation_clusters
```

Để chạy trực tiếp trên Google Colab GPU G4 (kết nối sẵn Google Drive), mở file [experiments/colab_sessions/g4_extract_signals_550.ipynb](./experiments/colab_sessions/g4_extract_signals_550.ipynb).

### Chạy lẻ một ứng dụng thuật toán bằng Flower CLI

Đặt `PYTHONPATH` trỏ về thư mục gốc repo để tiến trình con của Flower nhận diện gói `common/`:

```bash
# Linux / macOS
PYTHONPATH=. flwr run algo/T1_Data_Label_Distribution/FedImp

# Windows PowerShell
$env:PYTHONPATH = (Get-Location).Path
flwr run algo/T1_Data_Label_Distribution/FedImp
```

---

## 4. Tài liệu và kết quả trong repo

- Báo cáo kiểm toán `Y` cũ, thiết kế 15 tín hiệu riêng tư `t = 0` và kết quả validation 550 mẫu: [docs/bao_cao_tin_hieu_rieng_tu_llm.md](./docs/bao_cao_tin_hieu_rieng_tu_llm.md) và [Bao_Cao_Tin_Hieu_Cuc_Bo_Client_Nhom1.html](./Bao_Cao_Tin_Hieu_Cuc_Bo_Client_Nhom1.html)
- Tập dữ liệu hợp nhất 550 mẫu (`[X_signals | A_mean 12 thuật toán]`): [result/llm_ClientSignals_All12_550.jsonl](./result/llm_ClientSignals_All12_550.jsonl)
- Phương pháp cài đặt pha chuẩn bị hội tụ và đa worker GPU: [docs/llm_prep_implementation.md](./docs/llm_prep_implementation.md)
- Thiết kế chia và biến đổi dữ liệu động (`11` partitioners + `5` transforms): [docs/dynamic_round_partitioning_plan.md](./docs/dynamic_round_partitioning_plan.md)
- Thông số mạng `ResNet18CIFAR` và cấu hình thuật toán: [docs/hyperparams&config.md](./docs/hyperparams&config.md)
- Kế hoạch thử nghiệm 12 kịch bản và đo tương quan tín hiệu: [docs/experiment_plan.md](./docs/experiment_plan.md)
- Ghi chú trực quan về mặt loss dưới dữ liệu Non-IID: [docs/FL_Problems.md](./docs/FL_Problems.md)
- Tổng hợp và phân tích kết quả chạy benchmark: [result/result.txt](./result/result.txt)
