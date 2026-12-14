# Kế Hoạch Thiết Kế & Thực Nghiệm: Chia Dữ Liệu Động Theo Từng Vòng (Per-Round Dynamic Partitioning) Trong Flower

> **Mục tiêu:** Xây dựng cơ chế chia và biến đổi dữ liệu động trong Flower (`flwr`) sao cho **mỗi vòng giao tiếp `t`** có thể áp dụng **một kiểu phân chia (`Partitioner`) kết hợp một kiểu biến đổi (`Transform`) riêng**, vẫn đảm bảo 100% tính đồng bộ giữa các client, thống nhất định dạng đầu ra (`Unified Contract`), và tương thích trực tiếp với toàn bộ 17 thuật toán trong `algo/`.

---

## 1. Khảo sát mã nguồn hiện tại & 3 vấn đề kỹ thuật cần giải quyết

### 1.1. Hiện trạng trong repo `Son_Doanh`
- Repo đang dùng **Flower Message API hiện đại (`ClientApp` với `@app.train()` và `@app.evaluate()`)** trong [common/app_utils.py](../common/app_utils.py) và `algo/.../source/client_app.py`.
- **Điểm thuận lợi lớn:** Khác với kiến trúc `client_fn()` cũ (chỉ gọi `load_data()` 1 lần khi dựng client nên phải dời vào `fit()`), hàm `standard_client_train(msg, context)` (`@app.train()`) trong repo **đã được Flower gọi lại ở mỗi vòng `t`**. Hơn nữa, [common/strategy_base.py](../common/strategy_base.py) (`_build_train_messages`, dòng 61) đã tiêm sẵn `config["server-round"] = server_round` vào gói tin gửi xuống client.
- **Điểm nghẽn hiện tại:** [common/data.py](../common/data.py) (`load_cifar10_partition`) đang gắn cứng 1 kiểu chia duy nhất (`DirichletPartitioner` cố định theo `seed=42`) và cache theo `(partition_id, alpha, seed)`, nên mọi vòng đều nạp lại đúng một phân hoạch tĩnh.

### 1.2. Ba rủi ro nếu triển khai ngây thơ & Cách xử lý bắt buộc
1. **Lệch đồng bộ giữa các client trong cùng vòng `t` (Rủi ro nghiêm trọng nhất):**
   - Nếu mỗi client tự gọi `random.choice(PARTITION_LIST)` độc lập mà không khóa seed theo vòng, thì ở cùng vòng `t`, Client 0 có thể chia theo `InnerDirichlet` còn Client 1 lại chia theo `LogNormal` → dữ liệu bị **trùng lặp chéo** hoặc **bỏ sót** giữa các client.
   - **Giải pháp:** Dùng `round_seed = base_seed + server_round * 1009` (hoặc Server chủ động quyết định cặp `(partition_name, transform_name)` rồi gửi kèm qua `msg.content["config"]`). Mọi client ở vòng `t` chạy cùng `(partition_fn, transform_fn, round_seed)` → bảo toàn phân hoạch rời nhau $\bigsqcup_{k=0}^{K-1} D_k^{(t)} = D$, và sang vòng `t+1` tự động đổi kiểu.
2. **Chậm & tràn RAM nếu gọi lại `FederatedDataset` / `load_dataset` mỗi vòng:**
   - **Giải pháp:** Nạp toàn bộ tập dữ liệu gốc `(X_train [N, 3, 32, 32], y_train [N])` lên RAM **đúng 1 lần duy nhất** (`_BASE_DATASET_CACHE`). Ở mỗi vòng `t`, hàm chia chỉ tính toán trên mảng chỉ số `indices: np.ndarray` (mất ~5–20 ms trên CPU) và chỉ giữ cache của **vòng hiện tại `t`** (tránh phình RAM khi chạy 60–100 vòng).
3. **Không tương thích cấu trúc giữa Horizontal FL và Vertical / Graph FL:**
   - Trong cùng 1 mô hình CNN/ResNet cố định (CIFAR-10), chỉ nên xoay vòng giữa các kiểu chia **Horizontal FL** (Nhóm 1, 2, 3, 4, 5, 7, 8, 10, 11). Các nhóm thay đổi cấu trúc đầu vào/kiến trúc mạng như **Nhóm 9 (Vertical FL cắt cột)** và **Nhóm 12 (Graph Subgraph-FL)** không thể chạy chung trên cùng 1 mạng `ResNet18CIFAR` mà cần pipeline riêng.

---

## 2. Kiến trúc đề xuất: Tách 2 Danh sách + Quy ước Đầu ra Thống nhất

```mermaid
flowchart LR
    S["Server (vòng t)<br/>Gửi server-round + (tùy chọn) lịch chia"] --> C["Client k (@app.train)<br/>Đọc partition_id=k, server_round=t"]
    C --> L["load_dynamic_round_data(k, K, t, ...)"]
    L --> P["LIST 1: PARTITION_REGISTRY<br/>Chọn kiểu chia A → Dict[cid, indices]"]
    L --> T["LIST 2: TRANSFORM_REGISTRY<br/>Chọn biến đổi X → (img', label')"]
    P --> D["RoundDynamicDataset<br/>(Unified Output Contract)"]
    T --> D
    D --> O["Trả về đồng nhất:<br/>(trainloader, valloader, train_labels, round_meta)"]
```

### 2.1. Quy ước định dạng đầu ra thống nhất (Unified Output Contract)
Mọi tổ hợp `(Chia kiểu A, Biến đổi kiểu X)` và `(Chia kiểu B, Biến đổi kiểu Y)` đều **bắt buộc** đi qua cùng một giao diện chuẩn:

1. **Đầu ra của mọi hàm trong List 1 (`PartitionFn`):**
   ```python
   PartitionFn = Callable[[np.ndarray, np.ndarray, int, int, dict], dict[int, np.ndarray]]
   # Input:  (X_or_None, y_all, num_partitions, round_seed, params)
   # Output: {client_id: np.ndarray(dtype=np.int64)}  # 100% chỉ số rời nhau
   ```
2. **Đầu ra của mọi hàm trong List 2 (`TransformFn`):**
   ```python
   TransformFn = Callable[[torch.Tensor, int, int, int, int], tuple[torch.Tensor, int]]
   # Input:  (img_float_0_1 [3,H,W], label_int, client_id, num_partitions, round_seed)
   # Output: (img_transformed_0_1 [3,H,W], label_transformed_int)
   ```
   - Biến đổi hình ảnh diễn ra trên tensor chuẩn `[0, 1]` **trước bước `Normalize(mean, std)`** để không làm sai lệch biên độ nhiễu/độ sáng.
   - Nhãn sau biến đổi `label_transformed_int` được dùng nhất quán cho cả quá trình huấn luyện cục bộ **và** danh sách `train_labels` trả về cho các thuật toán `T1` (`FedImp`, `FedDisco`, `FedLA`).
3. **Đầu ra cuối của `load_dynamic_round_data(...)` (tương thích ngược với `common/app_utils.py`):**
   - `trainloader: DataLoader` — mỗi batch luôn là `{"img": FloatTensor[B, 3, 32, 32], "label": LongTensor[B]}`.
   - `valloader: DataLoader` — cùng format `{"img", "label"}`.
   - `train_labels: list[int]` — danh sách nhãn cục bộ của client `k` ở vòng `t` (đã áp dụng transform nhãn nếu có).
   - `round_meta: dict[str, Any]` — metadata tự mô tả vòng `t`: `{"server_round": t, "partition_name": A, "transform_name": X, "round_seed": s, "num_examples": n_k}`.

---

## 3. Danh mục 2 Danh sách (Ánh xạ từ Báo cáo Phân loại & Chẩn đoán)

### 3.1. Danh sách 1 — `PARTITION_REGISTRY` (Chia chỉ số mẫu `indices`)
Tận dụng trực tiếp logic toán học đã kiểm chứng trong thư mục [data-partition/](../data-partition/):

| Tên trong Registry | Nhóm Non-IID | Kịch bản chuẩn | Đặc trưng dữ liệu tạo ra |
| :--- | :--- | :---: | :--- |
| `balanced_iid` | Nhóm 1 | `S1` | Trộn đều (`shuffle=True`), chia đều `CV = 0`, `HD ≈ 0`. |
| `inner_dirichlet` | Nhóm 2 | `S2` | Khóa cỡ mẫu `CV = 0`, lệch nhãn sạch `Dir_C(α)`. |
| `classwise_dirichlet` | Nhóm 2 | `S2` | Chia từng lớp `Dir_K(α)` (kèm lệch cỡ mẫu phụ sinh). |
| `pathological_k2` | Nhóm 2 | `S2 / #C=2` | Khuyết cứng 80% lớp (mỗi client chỉ giữ đúng 2 lớp). |
| `majority_skew` | Nhóm 2 | `S3` | 70% client chung 2 lớp giống hệt nhau, 30% cân bằng. |
| `rare_class_isolated` | Nhóm 2 | `S4` | 10–20% client giữ độc quyền 2 lớp hiếm (`R_rare_max ≈ 1`). |
| `log_normal_quantity` | Nhóm 3 | `S5` | Nhãn IID nhưng cỡ mẫu lệch đuôi phải mượt `LogNormal(0, σ²)`. |
| `coupled_qty_label` | Nhóm 3 & 10 | `S5` | Lệch kép: client đông mẫu nhất đồng thời lệch nhãn mạnh nhất. |
| `fds_embedding` | Nhóm 4 | `S6` | Phân cụm đặc trưng/nhúng không cần nhãn (`FDS`) + Dirichlet. |
| `dirichlet_sinkhorn` | Nhóm 10 | `S2 sạch` | Cân bằng ma trận Sinkhorn-Knopp (`CV = 0`, hết lỗi thứ tự lớp). |
| `left_tail_overfit` | Nhóm 2 | `M5` | 20% client chỉ có 30–50 mẫu của 1 lớp (gây quá khớp đuôi trái). |

### 3.2. Danh sách 2 — `TRANSFORM_REGISTRY` (Biến đổi cục bộ theo client `k`)

| Tên trong Registry | Nhóm Non-IID | Loại tác động | Cơ chế biến đổi trên client `k` |
| :--- | :--- | :--- | :--- |
| `identity` | Mọi nhóm | Không đổi | Giữ nguyên ảnh & nhãn gốc (cô lập thuần túy phép chia List 1). |
| `gaussian_noise_graded` | Nhóm 4 | Feature `P(x)` | Cộng nhiễu chuẩn $\mathcal{N}(0, (\sigma \cdot k / K)^2)$ tăng dần theo client ID. |
| `rotation_clusters` | Nhóm 4 | Feature `P(x)` | Xoay ảnh theo 4 cụm góc `{0°, 90°, 180°, 270°}` theo `k % 4`. |
| `brightness_contrast_shift` | Nhóm 4 (`S6`) | Feature `P(x)` | Dịch độ sáng & độ tương phản riêng theo từng miền client (an toàn nhãn). |
| `cluster_label_swapping` | Nhóm 5 (`M3`) | Concept `P(y\|x)` | Chia `M` cụm client, đảo nhãn các cặp lớp theo cụm (tạo góc cập nhật `>90°`). |
| `heterogeneous_label_noise` | Nhóm 5 (`S7`) | Label Noise | Đảo nhãn ngẫu nhiên 20%–40% mẫu ở 40% client (mô phỏng `FedNoisy`). |

### 3.3. Chế độ lập lịch chọn cặp `(A, X)` theo vòng `t`
Hỗ trợ 3 chế độ cấu hình qua `run_config["dynamic-schedule-mode"]`:
1. **`random` (Ngẫu nhiên có kiểm soát theo seed vòng):** Mỗi vòng `t` bốc ngẫu nhiên 1 hàm từ `PARTITION_REGISTRY` và 1 hàm từ `TRANSFORM_REGISTRY` bằng `rng(round_seed)` (có tùy chọn **ma trận loại trừ** để tránh ghép vô nghĩa như `cluster_label_swapping` + `heterogeneous_label_noise` đồng thời).
2. **`cyclic` (Xoay vòng tuần tự):** Vòng `t` lấy cặp thứ `t % len(SCHEDULE)` để đảm bảo mọi chế độ xuất hiện đủ số lần khi chạy ít vòng.
3. **`phased` (Theo pha huấn luyện — phục vụ thí nghiệm `Dynamic Switching`):** Ví dụ: Vòng `1–10` dùng `balanced_iid + identity` (pha đầu sạch) → Vòng `11–25` dùng `inner_dirichlet + brightness_contrast_shift` (lệch nhãn + đặc trưng) → Vòng `26–40` dùng `classwise_dirichlet + heterogeneous_label_noise` (nhiễu nhãn).

---

## 4. Kế hoạch chỉnh sửa / tạo tệp trong workspace

Để **không phá vỡ** bất kỳ thuật toán nào đang chạy ổn định trong `algo/`, toàn bộ cơ chế mới sẽ được thiết kế theo hướng **mở rộng tương thích ngược (opt-in qua `run_config`)**:

1. **Tạo mới `common/dynamic_partition.py`:**
   - Chứa `_BASE_CIFAR10_CACHE` (nạp CIFAR-10 vào RAM 1 lần).
   - Chứa `PARTITION_REGISTRY` (List 1), `TRANSFORM_REGISTRY` (List 2), `RoundSchedule` (`random` / `cyclic` / `phased`) và `RoundDynamicDataset`.
   - Cung cấp hàm chuẩn `load_dynamic_cifar10_partition(partition_id, num_partitions, batch_size, server_round, ...)` trả về `(trainloader, valloader, train_labels, round_meta)`.
2. **Cập nhật nhẹ `common/strategy_base.py` & `common/app_utils.py`:**
   - Đảm bảo `server-round` luôn có mặt trong `msg.content["config"]` cho cả `FedAvg` lẫn `WeightedFedAvg`.
   - Trong `standard_client_train()` (`common/app_utils.py`): nếu `context.run_config.get("dynamic-partition", False)` là `True` → tự động chuyển sang gọi `load_dynamic_cifar10_partition(..., server_round=msg.content["config"].get("server-round", 1))`; nếu `False` → giữ nguyên 100% hành vi tĩnh cũ.
   - Đính kèm `round_meta` (`partition_name`, `transform_name`) vào log vòng của server để đối chiếu trực tiếp với bộ 12 cảm biến `s_t`.
3. **Tạo script thực nghiệm kiểm chứng `experiments/test_dynamic_round_partition.py`:**
   - Chạy độc lập kiểm thử đồng bộ, tính bất biến đầu ra và chạy thử nghiệm 1 phiên Flower ngắn (ví dụ 6–10 vòng) với `FedAvg` và 1–2 thuật toán trong `algo/`.

---

## 5. Kế hoạch kiểm chứng (Verification Plan) trước khi chạy thí nghiệm lớn

1. **Unit Test 1 — Đồng bộ phân hoạch trong cùng vòng `t`:** Gọi `load_dynamic_cifar10_partition` cho tất cả `k = 0..9` ở cùng `server_round = 3` → xác nhận mọi client nhận **cùng tên `(partition_name, transform_name)`**, tập chỉ số train+val không giao nhau và hợp lại đủ 100% tập dữ liệu (trừ kịch bản cố ý cắt mẫu như `left_tail_overfit`).
2. **Unit Test 2 — Thay đổi thực sự giữa các vòng:** So sánh `server_round = 1, 2, 3, 4, 5` → xác nhận kiểu chia/biến đổi và chỉ số `HD`, `CV(|D_k|)` thay đổi rõ rệt theo từng vòng.
3. **Unit Test 3 — Tính đồng nhất định dạng (`Unified Contract`):** Lặp qua toàn bộ tổ hợp `(A, X)` trong 2 Registry → kiểm tra mọi batch đều trả về `img.shape == (B, 3, 32, 32)`, `img.dtype == float32`, `label.dtype == int64`, không có `NaN/Inf`.
4. **Integration Test — Chạy thử trong Flower:** Chạy 6 vòng Flower (`flwr` / runner) với `dynamic-partition = True`, in bảng log từng vòng gồm: `Round | Partition | Transform | HD | CV | Train Loss | Global Test Acc`.

---

## 6. Câu hỏi cần chốt trước khi bắt đầu cài đặt & thực nghiệm

1. **Tập dữ liệu thử nghiệm:** Bạn muốn chạy thực nghiệm đầu tiên trên **CIFAR-10** (đã có sẵn trong `common/data.py`) hay dùng trước **tập giả lập nhẹ trên CPU** để chạy test nhanh trong vài giây rồi mới nối vào CIFAR-10?
2. **Chế độ chọn theo vòng:** Bạn muốn ưu tiên test chế độ **`random`** (mỗi vòng bốc ngẫu nhiên 1 cặp từ 2 list như trong ảnh chat) hay chạy thử cả 3 chế độ **`random` / `cyclic` / `phased`**?
3. **Thuật toán FL dùng để test vòng đầu:** Bắt đầu với **`FedAvg`** trước để kiểm tra pipeline, hay chạy song song thêm **`FedA2W` / `FedAAW` / `RegSimAgg`** để quan sát ngay phản ứng của từng thuật toán khi kiểu dữ liệu đổi theo vòng?
