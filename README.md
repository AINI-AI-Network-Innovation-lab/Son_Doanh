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
│   ├── llm_prep_implementation.md       # Phương pháp cài đặt pha chuẩn bị 550 mẫu [Y | A] và tối ưu Vòng 1 / GPU
│   ├── dynamic_round_partitioning_plan.md # Thiết kế 11 hàm chia và 5 hàm biến đổi dữ liệu theo hợp đồng thống nhất
│   ├── hyperparams&config.md            # Cấu trúc mạng ResNet18CIFAR và thông số các thuật toán
│   ├── experiment_plan.md               # Kế hoạch thử nghiệm kịch bản và tương quan dữ liệu - tín hiệu
│   └── FL_Problems.md                   # Ghi chú trực quan về mặt loss dưới dữ liệu Non-IID
├── result/                              # Kết quả chạy benchmark trên CIFAR-10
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
├── llm_selector/                        # Bộ chuẩn bị mẫu [Y | A] (550 mẫu) và lắp prompt chọn thuật toán T1-T2-T3 bằng LLM
│   ├── algo_catalog.py                  # Danh mục đánh chỉ số 1..6 thuật toán T1-T2-T3 (tín hiệu chuẩn bài báo gốc) và lưới 55 combo
│   ├── signal_extractor.py              # Trích xuất ma trận tín hiệu Y = [Y1..Y6] (6 x k) ở cuối vòng 1 đúng công thức gốc
│   ├── fast_ops.py                      # Nhân huấn luyện/đánh giá CUDA bfloat16 không đồng bộ .item() từng batch
│   ├── prep_runner.py                   # Chạy 6 thuật toán đa worker GPU với dừng sớm 5 vòng không tăng để lấy vector A
│   ├── merger.py                        # Gộp và kiểm toán đủ 550 mẫu từ 5 session chạy song song
│   └── prompt_builder.py                # Sinh System Prompt + Context JSON và kiểm tra JSON đầu ra của LLM
├── experiments/
│   ├── run_prep_phase.py                # CLI chạy Pha chuẩn bị sinh mẫu [Y | A] (chia theo 5 session)
│   ├── build_llm_prompt.py              # CLI gộp 550 mẫu và xuất prompt hoàn chỉnh cho Pha prompt
│   ├── colab_sessions/                  # 5 notebook Colab chạy song song 55 combo (110 mẫu / session)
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

### Chạy Pha chuẩn bị `[Y | A]` (550 mẫu trên 5 session song song) và Pha prompt cho LLM

```bash
# Chạy 1 trong 5 session song song (mỗi session phụ trách 11 combo x 10 seed = 110 mẫu)
python experiments/run_prep_phase.py --session-id 1 --require-gpu

# Gộp kết quả từ 5 session thành dataset_550.jsonl và sinh System Prompt + Context JSON
python experiments/build_llm_prompt.py --query-partition inner_dirichlet --query-transform identity
```

Để chạy song song trên 5 tab/tài khoản Google Colab GPU, mở 5 file notebook trong [experiments/colab_sessions/](./experiments/colab_sessions/).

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

- Phương pháp cài đặt pha chuẩn bị `[Y | A]`, cơ chế gộp Vòng 1 và đa worker GPU: [docs/llm_prep_implementation.md](./docs/llm_prep_implementation.md)
- Thiết kế chia và biến đổi dữ liệu động (`11` partitioners + `5` transforms): [docs/dynamic_round_partitioning_plan.md](./docs/dynamic_round_partitioning_plan.md)
- Thông số mạng `ResNet18CIFAR` và cấu hình thuật toán: [docs/hyperparams&config.md](./docs/hyperparams&config.md)
- Kế hoạch thử nghiệm 12 kịch bản và đo tương quan tín hiệu: [docs/experiment_plan.md](./docs/experiment_plan.md)
- Ghi chú trực quan về mặt loss dưới dữ liệu Non-IID: [docs/FL_Problems.md](./docs/FL_Problems.md)
- Tổng hợp và phân tích kết quả chạy benchmark: [result/result.txt](./result/result.txt)
