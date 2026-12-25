# Thông số mạng ResNet18 và cấu hình thuật toán

Tài liệu này ghi lại cấu trúc mạng `ResNet18CIFAR`, thông số huấn luyện trên CIFAR-10 và siêu tham số riêng của các thuật toán đang cài đặt trong repo.

---

## 1. Kiến trúc mạng `ResNet18CIFAR` (`common/models.py`)

Mạng `resnet18` gốc của ImageNet (`224x224`) làm mất thông tin không gian quá sớm nếu áp thẳng lên ảnh CIFAR-10 (`32x32`). Lớp `ResNet18CIFAR` điều chỉnh phần đầu mạng (stem) để giữ độ phân giải đặc trưng:

| Thành phần | Thiết lập trong `ResNet18CIFAR` | Kích thước đầu ra (với ảnh `3x32x32`) |
| :--- | :--- | :--- |
| `conv1` | `Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)` (thay cho `7x7, stride=2`) | `64 x 32 x 32` |
| `bn1` + `relu` | `BatchNorm2d(64)` + `ReLU(inplace=True)` | `64 x 32 x 32` |
| `maxpool` | `Identity()` (loại bỏ tầng `MaxPool2d(3x3, stride=2)`) | `64 x 32 x 32` |
| `layer1` | 2 khối `BasicBlock(64 -> 64, stride=1)` | `64 x 32 x 32` |
| `layer2` | 2 khối `BasicBlock(64 -> 128, stride=2)` + shortcut `1x1` | `128 x 16 x 16` |
| `layer3` | 2 khối `BasicBlock(128 -> 256, stride=2)` + shortcut `1x1` | `256 x 8 x 8` |
| `layer4` | 2 khối `BasicBlock(256 -> 512, stride=2)` + shortcut `1x1` | `512 x 4 x 4` |
| `avgpool` | `AdaptiveAvgPool2d((1, 1))` + `flatten` | `512` |
| `fc` | `Linear(512, 10)` | `10` (logits cho 10 lớp CIFAR-10) |

- Tổng số tham số huấn luyện: `11,173,962`.
- Cách xử lý `BatchNorm2d` khi gộp tại server (`common/training.py`):
  - Với các thuật toán gộp trung bình có trọng số (`FedAvg`, `FedImp`, `FedLA`, `FedGBE`, `FedA2W`, `FedAAW`, `RegSimAgg`, `FedAdp`), cả tham số học được và `running_mean` / `running_var` được tính trung bình có trọng số tương ứng, giữ nguyên kiểu số nguyên cho `num_batches_tracked`.
  - Với các thuật toán cập nhật theo vector độ dời phẳng (`FedAWARE`, `FedMGDA+`), hàm `flatten_state_dict` tách riêng tham số học được khỏi `running_mean` / `running_var`; bước nhảy pseudo-gradient chỉ áp vào trọng số học được, còn thống kê `BatchNorm` lấy trung bình từ các client tham gia trong vòng đó.

Ngoài `resnet18`, `common/models.py` còn cung cấp `resnet20` (`~0.27M` tham số), `splitcnn` và `simplecnn` (`~62K` tham số, không dùng `BatchNorm`) qua tham số dòng lệnh `--model`.

---

## 2. Cấu hình huấn luyện chuẩn cho thực nghiệm 550 mẫu (`ResNet20`)

Đây là bộ thông số chuẩn dùng xuyên suốt cho cả 12 thuật toán tổng hợp (`T1` đến `T6`) trong lưới thực nghiệm `55` tổ hợp x `10` seed = `550` mẫu (`experiments/run_prep_phase.py` và `experiments/run_t456_phase.py`):

| Nhóm cấu hình | Tham số | Giá trị | Ghi chú |
| :--- | :--- | :--- | :--- |
| Kiến trúc mạng | `model` | `resnet20` | Mạng ResNet-20 cho CIFAR-10 (`~0.27M` tham số), khởi tạo cùng `w_0` theo `seed` |
| Liên kết (FL) | `max-rounds` / `patience` | `30` / `5` | Dừng sớm khi trung bình độ chính xác `mean_acc` của 10 client không tăng sau 5 vòng |
| Liên kết (FL) | `num-partitions` | `10` | Tổng số client trong mô phỏng (`cid = 0..9`) |
| Liên kết (FL) | `fraction-train` | `1.0` | Chọn đủ 10/10 client mỗi vòng (riêng `RegSimAgg` lọc theo `window-size`) |
| Tách đánh giá | `test-size` | `0.2` | Mỗi client giữ cố định 80% mẫu cho `trainloader` và 20% mẫu cho `valloader` |
| Chuẩn hóa ảnh | `CIFAR10_STD_NORM` | `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2023, 0.1994, 0.2010)` | Chuẩn hóa sau khi áp phép biến đổi miền ảnh trên `[0, 1]` |
| Tối ưu cục bộ | `optimizer` | `SGD (foreach=True)` | `momentum = 0.9`, `weight_decay = 5e-4` |
| Tối ưu cục bộ | `local-epochs` | `3` | Số epoch huấn luyện trên mỗi client ở mỗi vòng |
| Tối ưu cục bộ | `batch-size` | `256` | Cỡ batch huấn luyện tại client (`2048` khi đánh giá gộp trên GPU) |
| Lịch giảm `lr` | `lr` / `lr-schedule` | `0.05 -> 0.001` (`cosine`) | Giảm dần theo hàm cosine từ vòng 1 đến `max-rounds` |
| Hạt giống gốc | `DEFAULT_10_SEEDS` | `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]` | Đồng bộ tuyệt đối giữa `T1..T3`, `T4..T6` và trích xuất tín hiệu `t = 0` |

Lưu ý: Khi chạy lẻ từng ứng dụng qua lệnh `flwr run .` bên trong từng thư mục `algo/...`, cấu hình mặc định trong `pyproject.toml` dùng mạng nhẹ `SimpleCNN` (`20` vòng, `local-epochs = 2`, `batch-size = 32`, `learning-rate = 0.01`, `dataset-alpha = 0.5`) để kiểm tra nhanh trên CPU.

---

## 3. Siêu tham số riêng của từng thuật toán

Các siêu tham số dưới đây được đọc trực tiếp từ `pyproject.toml` của từng thuật toán khi chạy runner:

### 3.1. Nhóm 8 thuật toán chính trong bản chạy benchmark

| Thuật toán | Trục tín hiệu | Siêu tham số riêng | Ý nghĩa trong công thức gộp |
| :--- | :--- | :--- | :--- |
| `FedImp` | `T1` - Phân phối nhãn | `impurity-tau = 0.7`, `num-classes = 10` | Nhiệt độ `tau` trong `n_i * exp(S_i / tau)` nhằm ưu tiên client có entropy nhãn `S_i` cao |
| `FedLA` | `T1` - Phân phối nhãn | `num-classes = 10` | Đếm số mẫu từng lớp `S(c_i, l_j)` để tính tổng tỷ phần đóng góp theo từng lớp trên toàn hệ thống |
| `FedGBE` | `T2` - Hàm mất mát | `gbe-eps = 1e-6`, `hellinger-eps = 0.2`, `num-delta-points = 10`, `loss-bound-m = 1.0` | Ước lượng cận rủi ro tổng quát hóa qua khoảng cách Hellinger và JSD loss để giảm trọng số client có loss/phương sai cao |
| `FedA2W` | `T2` - Hàm mất mát | `push-factor = 1.0`, `skew-threshold = 1.0` | Dùng ngưỡng độ lệch `|sk| >= 1.0` để chuyển điểm neo từ `Mean` sang `Median` và phạt khoảng cách bằng `push-factor` |
| `FedAAW` | `T3` - Gradient trước SGD | `aaw-beta = 0.01`, `aaw-gamma = 1.0`, `aaw-eps = 1e-8` | Hệ số Softmax từ điều kiện KKT trên đại lượng `1 / (R_k^t + eps)`, với `R_k^t` là tích lũy bình phương chuẩn gradient trước huấn luyện |
| `FedAWARE` | `T4` - Độ dời sau SGD | `momentum-alpha = 0.5`, `server-lr = 1.0`, `frank-wolfe-iters = 20` | Hệ số EMA cho bộ nhớ độ dời `m_i^t`, số bước Frank-Wolfe giải bài toán chuẩn nhỏ nhất (Min-Norm) và bước nhảy tại server |
| `FedMGDA+` | `T4` - Độ dời sau SGD | `epsilon = 0.5`, `server-lr = 1.0` | Bán kính ràng buộc `||lambda - lambda_0||_inf <= epsilon` quanh trọng số cỡ mẫu khi tìm hướng giảm chung Pareto |
| `RegSimAgg` | `T5` - Đám mây tham số | `window-size = 5`, `reg-start-round = 10`, `reg-eps = 1e-5` | Chọn `5` client mỗi vòng theo cửa sổ trượt; kết hợp độ gần `L1` tới tâm cửa sổ với tỷ lệ mẫu, và từ vòng `11` chia thêm cho độ biến thiên tham số `||p_prev - p||_1` |

### 3.2. Các thuật toán chọn và baseline còn lại trong repo

| Thuật toán | Nhóm | Siêu tham số riêng mặc định |
| :--- | :--- | :--- |
| `FedDisco` | `T1` | `disco-a = 0.5`, `disco-b = 0.1`, `moon-mu = 1.0`, `temperature = 0.5` |
| `FedAWA` | `T4` | `awa-lr = 0.01`, `awa-steps = 20`, `reg-gamma = 1.0` |
| `FedCW` | `T5` | `alpha-init = 1.0`, `decay-lambda = 0.05`, `min-clients = 2`, `beta = 1.0` |
| `ShapFed-WA` | `T6` | `cssv-mu = 0.2` (hệ số làm mượt EMA trên độ tương đồng cosine hàng lớp `fc` cuối) |
| `FedAdp` | `Baseline` | `decrease-speed = 1.0` (hàm phi tuyến Gompertz theo góc hợp giữa gradient cục bộ và toàn cục) |
| `fedprox`, `SCAFFOLD`, `MOON` | `Baseline` | `fedprox`: `mu = 0.01`; `SCAFFOLD`: `server-lr = 1.0`; `MOON`: `mu = 1.0`, `temperature = 0.5` |
