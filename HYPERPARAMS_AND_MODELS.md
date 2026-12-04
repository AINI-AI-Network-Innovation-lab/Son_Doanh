# Tóm Tắt Siêu Tham Số & Kiến Trúc Mạng (17 Thuật Toán + Runner Benchmark)

Tài liệu tổng hợp ngắn gọn cấu hình mặc định trong `pyproject.toml`, kiến trúc mạng sử dụng, và cấu hình nâng cao dùng trong [run_2tbedu15m_cifar10.py](./experiments/run_2tbedu15m_cifar10.py).

---

## 1. Các Kiến Trúc Mạng trong [common/models.py](./common/models.py)

| Tên / Registry key | Cấu trúc ngắn gọn | Quy mô & Ghi chú | Thuật toán sử dụng mặc định |
| :--- | :--- | :--- | :--- |
| **`SimpleCNN`** (`simplecnn`) | `Conv(3→6, k=5) → Pool → Conv(6→16, k=5) → Pool → FC(400→120→84→10)` | ~62K tham số, không `BatchNorm` | 11 thuật toán mới (`T1`–`T6`, trừ `FedDisco`) và `Baseline/FedAdp` |
| **`ContrastiveCNN`** | `Conv(3→32)+BN → Pool → Conv(32→64)+BN → Pool → FC(4096→256) → proj_head(256→256→128) → fc2(128→10)` | Trả về `(logits, z)` cho contrastive loss | `T1/FedDisco`, `Baseline/MOON/Doanh` |
| **CNN 2-Conv + BN** *(Doanh)* | `Conv(3→32, k=3)+BN → Pool → Conv(32→64, k=3)+BN → Pool → FC(4096→256→10)` | Không projection head | `Baseline/fedprox/Doanh`, `Baseline/SCAFFOLD/Doanh` |
| **`SplitLayerCNN`** (`splitcnn`) | 6 khối `ConvBlock` (`3→32→64(P)→128→128(P)→256→256(P)`) + `AdaptiveAvgPool2d(1,1)` → `classifier(256→10)` | `MOON/Son` có thêm `proj_head(256→256→256)` | `Baseline/*/Son` (`fedavg`, `fedprox`, `SCAFFOLD`, `MOON`) |
| **`ResNet20`** (`resnet20`) | Stem `Conv(3→16, k=3)+BN` → 3 stage (`16/32/64`, 3 block/stage) → `AvgPool` → `linear(64→10)` | ~0.27M tham số (chuẩn CIFAR-10 ResNet-20) | Runner thực nghiệm (`--model resnet20`) |
| **`ResNet18CIFAR`** (`resnet18`) | `torchvision.resnet18` sửa `conv1 = Conv(3→64, k=3, s=1)` & bỏ `maxpool` (`Identity`) → `fc(512→10)` | ~11.17M tham số (**Max Option** cho CIFAR-10) | Runner thực nghiệm (`--model resnet18`, mặc định) |

---

## 2. Siêu Tham Số Chuẩn Chung (`[tool.flwr.app.config]`)

- **11 ứng dụng thuật toán mới (`T1`–`T6` trừ `FedDisco`):** `num-server-rounds = 20`, `num-partitions = 10`, `fraction-train = 1.0`, `fraction-evaluate = 1.0`, `local-epochs = 2`, `learning-rate = 0.01`, `batch-size = 32`, `dataset-alpha = 0.5`, `seed = 42` (`SGD`, `momentum = 0.9`).
- **Runner Max Option ([experiments/run_2tbedu15m_cifar10.py](./experiments/run_2tbedu15m_cifar10.py)):** `--model resnet18`, `--rounds 60`, `--local-epochs 3`, `--batch-size 64`, `--lr 0.05` (`--lr-schedule cosine` xuống `--min-lr 0.001`), `--weight-decay 5e-4`, `--augment` bật (`RandomCrop(32, pad=4)` + `RandomHorizontalFlip` + `CIFAR10_STATS_NORM`), `--alpha 0.5`, `--seed 42`.

---

## 3. Siêu Tham Số Đặc Thù của 12 Thuật Toán Được Chọn (`T1`–`T6`)

| Trục | Thuật toán | Siêu tham số đặc thù (mặc định trong `pyproject.toml`) | Ý nghĩa ngắn gọn |
| :--- | :--- | :--- | :--- |
| **T1** | **FedDisco** | `moon-mu = 1.0`, `temperature = 0.5`, `disco-a = 0.5`, `disco-b = 0.1` *(15 rounds, bs=32)* | Trọng số $\text{ReLU}(n_k - a d_k + b)$; đặt `moon-mu = 0.0` khi benchmark thuần weighting |
| **T1** | **FedImp** | `impurity-tau = 0.7`, `num-classes = 10` | Nhiệt độ Softmax $\tau$ khuếch đại client có entropy nhãn $S_i$ cao |
| **T1** | **FedLA** | `num-classes = 10` | Số lớp $C$ để lập vector đếm nhãn $S(c_i, l_j)$ trên từng client |
| **T2** | **FedGBE** | `gbe-eps = 1e-6`, `hellinger-eps = 0.2`, `num-delta-points = 10`, `loss-bound-m = 1.0` | Bán kính Hellinger tối đa $\epsilon$, số điểm chia $\delta$, cận loss JSD $M$, hệ số ổn định mẫu số $\varepsilon$ |
| **T2** | **FedA2W** | `push-factor = 1.0`, `skew-threshold = 1.0` | Hệ số phạt khoảng cách $pf$ và ngưỡng $|sk|$ chọn `Mean` vs `Median` |
| **T3** | **FedAAW** | `aaw-beta = 0.01`, `aaw-gamma = 1.0`, `aaw-eps = 1e-8` | Hệ số KKT Softmax cho hạng tử $1/(R_k^t + \varepsilon)$ (bình phương chuẩn gradient trước SGD) |
| **T4** | **FedAWARE** | `momentum-alpha = 0.5`, `server-lr = 1.0`, `frank-wolfe-iters = 20` | Hệ số EMA bộ đệm $m_i^t$, bước nhảy server $\eta_g$, số vòng Frank-Wolfe tìm min-norm |
| **T4** | **FedAWA** | `awa-lr = 0.01`, `awa-steps = 20`, `reg-gamma = 1.0` | Tốc độ & số bước Adam tối ưu trọng số $\lambda$, hệ số điều chuẩn $1 - \cos(\sum \lambda_k \theta_k, \theta_g)$ |
| **T4** | **FedMGDA+** | `epsilon = 0.5`, `server-lr = 1.0` | Bán kính ràng buộc $\|\lambda - \lambda_0\|_\infty \le \epsilon$ trong QP và bước nhảy $\eta_t$ |
| **T5** | **RegSimAgg** | `window-size = 5`, `reg-start-round = 10`, `reg-eps = 1e-5` | Kích thước cửa sổ trượt chọn client; vòng bắt đầu chia điều chuẩn biến thiên $L_1$; hằng số $\varepsilon$ |
| **T5** | **FedCW** | `alpha-init = 1.0`, `decay-lambda = 0.05`, `min-clients = 2`, `beta = 1.0` | Tỷ lệ chọn suy giảm $\alpha_t = \alpha_0 e^{-\lambda t}$, số client tối thiểu, nhiệt độ thưởng $d_k$ |
| **T6** | **ShapFed-WA** | `cssv-mu = 0.2` | Hệ số momentum làm mượt ma trận CSSV $\Gamma$ qua các vòng |

---

## 4. Siêu Tham Số Nhóm Đường Cơ Sở (`algo/Baseline/`)

| Thuật toán | Biến thể / Cấu hình chính trong `pyproject.toml` | Siêu tham số đặc thù |
| :--- | :--- | :--- |
| **fedavg** (`Son`) | `50` rounds, `20` clients (`fraction-train = 0.5`), `E = 5`, `lr = 0.05`, `bs = 64`, `alpha = 0.5` | Không có |
| **FedAdp** | `30` rounds, `10` clients (`fraction-train = 1.0`), `E = 1`, `lr = 0.01`, `bs = 32` | `decrease-speed = 1.0`, `random-steps = false`, `min-steps-ratio = 0.2` |
| **fedprox** | `Doanh`: `15` rounds, `lr = 0.01`, `bs = 32`, `E = 2` · `Son`: `50` rounds, `lr = 0.05`, `bs = 64`, `E = 5` | `mu = 0.01` (`Son`) |
| **SCAFFOLD** | `Doanh`: `15` rounds, `lr = 0.01`, `bs = 32`, `E = 2` · `Son`: `50` rounds, `lr = 0.05`, `bs = 64`, `E = 5` | `Doanh`: `server-lr = 1.0`, `entropy-gamma = 1.0`, `use-mej-filter = true` · `Son`: `random-steps = false`, `min-steps-ratio = 0.2` |
| **MOON** | `Doanh`: `15` rounds, `lr = 0.01`, `bs = 32`, `E = 2` · `Son`: `50` rounds, `lr = 0.05`, `bs = 64`, `E = 5` | `Doanh`: `moon-mu = 1.0`, `temperature = 0.5`, `disco-a = 0.5`, `disco-b = 0.1` · `Son`: `mu = 1.0`, `temperature = 0.5`, `random-steps = false`, `min-steps-ratio = 0.2` |
