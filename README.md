# Son_Doanh - Federated Learning Non-IID & Privacy-Safe Signal Benchmark

Kho mã nguồn cài đặt và thực nghiệm **12 thuật toán tổng hợp mô hình Học liên kết** (phân nhóm theo 6 không gian tín hiệu `T1` đến `T6`, kèm 5 thuật toán đối chứng `Baseline`) trên lưới **`55` kịch bản Non-IID (`11` cách chia x `5` phép biến đổi) x `10` seed = `550` mẫu** trên tập CIFAR-10, kết hợp trích xuất **15 tín hiệu đặc trưng dữ liệu cục bộ bảo đảm riêng tư tại thời điểm $t = 0$** và tổng hợp bộ kết quả chuẩn trong `results/`.

---

## 1. Cấu trúc thư mục

```text
FL/
├── README.md                                  # Tổng quan cấu trúc repo, quy trình thực nghiệm và kết quả
├── requirements.txt                           # Danh sách thư viện Python cần cài đặt
├── algo/                                      # 12 thuật toán tổng hợp (T1..T6) và 5 thuật toán đối chứng (Flower Apps)
│   ├── Baseline/                              # 5 baseline: fedavg, FedAdp, fedprox, SCAFFOLD, MOON
│   ├── T1_Data_Label_Distribution/            # Trục 1 - Phân phối nhãn và cỡ mẫu (FedDisco, FedImp, FedLA)
│   ├── T2_Loss_Based/                         # Trục 2 - Tín hiệu hàm mất mát (FedGBE, FedA2W)
│   ├── T3_Pre_Update_Gradient/                # Trục 3 - Chuẩn gradient trước huấn luyện cục bộ (FedAAW)
│   ├── T4_Update_Gradient_Alignment/          # Trục 4 - Độ dời và căn chỉnh cập nhật sau SGD (FedAWARE, FedAWA, FedMGDA+)
│   ├── T5_Parameter_Cloud/                    # Trục 5 - Hình học đám mây tham số (RegSimAgg, FedCW)
│   └── T6_Last_Layer_Geometry/                # Trục 6 - Hình học tầng phân loại cuối (ShapFed-WA)
├── common/                                    # Thư viện nền dùng chung cho tất cả thuật toán và runner
│   ├── dynamic_data/                          # 11 hàm chia (partitioners) + 5 hàm biến đổi (transforms) + hợp đồng kiểm tra
│   ├── models.py                              # Kiến trúc mạng: SimpleCNN, SplitLayerCNN, ResNet20, ResNet18CIFAR
│   ├── data.py                                # Tiện ích nạp CIFAR-10, thống kê nhãn và entropy Shannon
│   ├── training.py                            # Vòng lặp train/test, xử lý BatchNorm và khoảng cách tham số
│   ├── strategy_base.py                       # Lớp nền WeightedFedAvg và StatefulGlobalStrategy tại server
│   └── app_utils.py                           # Khởi tạo nhanh ClientApp và ServerApp của Flower
├── data-partition/                            # Thư viện tham chiếu độc lập mô phỏng 12 họ phân chia dữ liệu Non-IID
├── llm_selector/                              # Nhân thực nghiệm 550 mẫu, trích xuất tín hiệu riêng tư t=0 & bộ chọn Claude API
│   ├── algo_catalog.py                        # Danh mục 12 thuật toán (1..6 nhóm T1-T3, 7..12 nhóm T4-T6) và lưới 55 tổ hợp
│   ├── client_signals.py                      # Trích xuất 15 tín hiệu dữ liệu cục bộ bảo đảm riêng tư tại t=0 (CIFAR-10 & CIFAR-100)
│   ├── prompt_builder.py                      # Lọc mẫu tương đồng không rò rỉ và đóng gói System/Context Prompt 12 thuật toán
│   ├── claude_client.py                       # Trình gọi Anthropic Claude API (Prompt Caching, Tool Use, SSE Streaming & Cache)
│   ├── fast_ops.py                            # Toán tử huấn luyện và đánh giá nhanh trên CUDA AMP
│   ├── signal_extractor.py                    # Bộ nạp FastTensorLoader trên VRAM và trích xuất tín hiệu Vòng 1 đối chứng
│   ├── prep_runner.py                         # Runner đa tiến trình GPU + CUDA MPS cho 6 thuật toán T1-T2-T3
│   ├── t456_runner.py                         # Runner khớp hạt giống gốc cho 6 thuật toán T4-T5-T6
│   └── merger.py                              # Tiện ích đọc và gộp các tệp JSONL thực nghiệm
├── experiments/                               # Các script CLI thực nghiệm, kiểm định tín hiệu và notebook Colab GPU
│   ├── run_prep_phase.py                      # Pha 1: Chạy hội tụ 6 thuật toán T1..T3 trên 550 mẫu
│   ├── run_t456_phase.py                      # Pha 2: Chạy hội tụ 6 thuật toán T4..T6 khớp seed gốc trên 550 mẫu
│   ├── extract_client_signals_550.py          # Pha 3: Trích xuất 15 tín hiệu riêng tư t=0 cho 550 seed (không cần hội tụ)
│   ├── merge_final_llm_dataset.py             # Pha 4: Tổng hợp tín hiệu t=0 và độ chính xác 12 thuật toán vào results/
│   ├── validate_client_signals.py             # Kiểm định bất biến hoán vị, độ nhạy DP, ANOVA F và R^2 dự báo accuracy_mean
│   ├── algo12_executor.py                     # Động cơ thực thi chung FedAvg, MOON và 12 thuật toán T1..T6 (CIFAR-10 & CIFAR-100)
│   ├── run_claude_selector.py                 # Đánh giá offline trên 550 mẫu và chạy FL tĩnh/động với ClaudeSelector
│   ├── test_claude_all12_suite.py             # Bộ kiểm thử tự động 4 tầng cho dataset 550 mẫu, Claude API, 12 thuật toán & CIFAR-100
│   ├── visualize_partitions_and_transforms.py # Xuất biểu đồ nhiệt cho 11 cách chia và ảnh mẫu các phép biến đổi
│   ├── visualize_dynamic_partitions.py        # Trực quan hóa phân hoạch động qua các vòng giao tiếp
│   ├── run_dynamic_random_cifar10.py          # Thử nghiệm đổi ngẫu nhiên cách chia và biến đổi theo từng vòng
│   └── colab_sessions/                        # Notebook chạy trên Google Colab GPU (A100 / L4 / G4)
│       ├── session_1_identity.ipynb .. session_5_label_noise.ipynb
│       ├── g4_all55_t456_550.ipynb
│       ├── g4_extract_signals_550.ipynb
│       └── colab_claude_all12_eval.ipynb
├── docs/                                      # Tài liệu phương pháp thực nghiệm, thiết kế tín hiệu và báo cáo trực quan
│   ├── experimental_methodology_and_results.md # Phương pháp thực nghiệm 4 pha, kết quả 550 mẫu và thiết kế truy hồi L-NCA
│   ├── bao_cao_tin_hieu_rieng_tu_llm.md       # Kiểm toán ma trận Y cũ, đặc tả 15 tín hiệu t=0 và kết quả validation
│   ├── Privacy_Preserving_Signals_Client_Weighting_Report.md # Khảo sát lý thuyết tín hiệu riêng tư và gán trọng số client
│   ├── dynamic_round_partitioning_plan.md     # Thiết kế 11 hàm chia, 5 hàm biến đổi và hợp đồng dữ liệu thống nhất
│   ├── hyperparams&config.md                  # Cấu hình mạng ResNet20 / ResNet18CIFAR và siêu tham số 12 thuật toán
│   ├── FL_Problems.md                         # Ghi chú trực quan về mặt loss và mặt xác suất dưới dữ liệu Non-IID
│   └── reports/                               # Các báo cáo chuyên khảo HTML trực quan (SVG + mô phỏng tương tác) và slide
└── results/                                   # Toàn bộ kết quả thực nghiệm và tệp tổng hợp cuối cùng (550 mẫu)
    ├── client_signals_550.jsonl                    # 15 tín hiệu dữ liệu cục bộ riêng tư t=0 của 550 mẫu (Colab G4)
    ├── data_signal_and_accuracy_labels.jsonl       # Tệp tổng hợp chuẩn: [data_signals (15x10) | accuracy_mean (12 thuật toán)]
    ├── data_signal_and_accuracy_labels_summary.json # Bảng xếp hạng 12 thuật toán, thống kê phân hoạch/biến đổi & kiểm tra toàn vẹn
    ├── signal_validation_550.json                  # Số liệu kiểm định riêng tư, bất biến hoán vị và tương quan dự báo accuracy_mean
    ├── raw_runs/                              # Dữ liệu hội tụ gốc từ hai nhánh chạy GPU
    │   ├── t123_sessions/                     # session_1.jsonl .. session_5.jsonl (550 mẫu nhóm T1..T3)
    │   └── all12_550.jsonl                    # Kết quả hội tụ nhóm T4..T6 (550 mẫu)
    └── partition_visuals/                     # Hình minh họa 11 cách chia dữ liệu và các phép biến đổi trên CIFAR-10
```

---

## 2. Vai trò các file trong mỗi ứng dụng thuật toán (`algo/<Nhóm>/<Tên>/source/`)

Mỗi thuật toán trong `algo/` là một ứng dụng Flower độc lập có `pyproject.toml` riêng và thư mục `source/`:
- `client_app.py`: đăng ký `@app.train()` và `@app.evaluate()` trên `ClientApp`, nhận mô hình từ server, gọi `task.py` huấn luyện hoặc đánh giá cục bộ, tính tín hiệu phía client (nếu thuộc nhóm `T1..T3`) rồi đóng gói `ArrayRecord` + `MetricRecord` gửi về server.
- `server_app.py`: đọc siêu tham số từ `pyproject.toml`, khởi tạo mô hình toàn cục và đối tượng `strategy`, rồi vận hành vòng lặp liên kết qua `strategy.start()`.
- `strategy.py`: cài đặt công thức chọn client và tính trọng số tổng hợp mô hình theo đúng bài báo gốc của từng thuật toán.
- `task.py`: định nghĩa kiến trúc mạng, trình nạp dữ liệu và hàm huấn luyện cục bộ tại mỗi client.

---

## 3. Quy trình thực nghiệm và tổng hợp kết quả (4 pha, dừng ở bước tổng hợp `results/`)

### Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### Pha 1 & Pha 2: Chạy hội tụ 12 thuật toán (`T1..T3` và `T4..T6`) trên lưới 550 mẫu

```bash
# Pha 1: Chạy hội tụ 6 thuật toán T1..T3 (theo từng session 1..5, mỗi session 110 mẫu)
python experiments/run_prep_phase.py --session-id 1 --require-gpu

# Pha 2: Chạy hội tụ 6 thuật toán T4..T6 khớp 100% seed gốc với Pha 1
python experiments/run_t456_phase.py \
  --combo-start 0 --combo-end 55 \
  --t123-path results/raw_runs/t123_sessions \
  --output results/raw_runs/all12_550.jsonl \
  --require-gpu
```

### Pha 3 & Pha 4: Trích xuất 15 tín hiệu riêng tư `t = 0`, kiểm định và tổng hợp bộ dữ liệu 550 mẫu

```bash
# Pha 3 & 4: Trích xuất tín hiệu t=0 cho 550 seed và hợp nhất với kết quả hội tụ của cả 12 thuật toán
python experiments/extract_client_signals_550.py \
  --device auto \
  --output results/client_signals_550.jsonl \
  --merge-accuracies \
  --t123-dir results/raw_runs/t123_sessions \
  --all12-file results/raw_runs/all12_550.jsonl \
  --merged-output results/data_signal_and_accuracy_labels.jsonl \
  --summary-output results/data_signal_and_accuracy_labels_summary.json

# Chạy kiểm định riêng tư, bất biến hoán vị tên lớp, ANOVA F và R^2 trên toàn bộ 550 mẫu
python experiments/validate_client_signals.py \
  --t123-dir results/raw_runs/t123_sessions \
  --all12-jsonl results/raw_runs/all12_550.jsonl \
  --output results/signal_validation_550.json
```

Để chạy trực tiếp trên Google Colab GPU G4, sử dụng hai notebook trong `experiments/colab_sessions/`:
- Chạy hội tụ trọn 550 mẫu cho `T4..T6`: [experiments/colab_sessions/g4_all55_t456_550.ipynb](./experiments/colab_sessions/g4_all55_t456_550.ipynb)
- Trích xuất tín hiệu `t = 0` và tổng hợp kết quả 12 thuật toán: [experiments/colab_sessions/g4_extract_signals_550.ipynb](./experiments/colab_sessions/g4_extract_signals_550.ipynb)

### Chạy lẻ một ứng dụng thuật toán bằng Flower CLI

```bash
# Linux / macOS
PYTHONPATH=. flwr run algo/T1_Data_Label_Distribution/FedImp

# Windows PowerShell
$env:PYTHONPATH = (Get-Location).Path
flwr run algo/T1_Data_Label_Distribution/FedImp
```

---

## 4. Tài liệu phương pháp thực nghiệm và kết quả trong repo

- **Phương pháp thực nghiệm và mô tả chi tiết bộ kết quả 550 mẫu:** [docs/experimental_methodology_and_results.md](./docs/experimental_methodology_and_results.md)
- **Kiểm toán ma trận `Y` cũ, thiết kế 15 tín hiệu riêng tư `t = 0` và kết quả validation:** [docs/bao_cao_tin_hieu_rieng_tu_llm.md](./docs/bao_cao_tin_hieu_rieng_tu_llm.md) và bản HTML trực quan [docs/reports/Bao_Cao_Tin_Hieu_Cuc_Bo_Client_Nhom1.html](./docs/reports/Bao_Cao_Tin_Hieu_Cuc_Bo_Client_Nhom1.html)
- **Thiết kế 11 hàm chia và 5 hàm biến đổi dữ liệu theo hợp đồng thống nhất:** [docs/dynamic_round_partitioning_plan.md](./docs/dynamic_round_partitioning_plan.md)
- **Cấu hình mạng `ResNet20` / `ResNet18CIFAR` và siêu tham số các thuật toán:** [docs/hyperparams&config.md](./docs/hyperparams&config.md)
- **Tệp dữ liệu tổng hợp cuối cùng (`550` mẫu, `15` tín hiệu riêng tư + nhãn độ chính xác `12` thuật toán):** [results/data_signal_and_accuracy_labels.jsonl](./results/data_signal_and_accuracy_labels.jsonl) và [results/data_signal_and_accuracy_labels_summary.json](./results/data_signal_and_accuracy_labels_summary.json)
