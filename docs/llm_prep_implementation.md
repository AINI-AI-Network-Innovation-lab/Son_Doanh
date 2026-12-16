# Phương pháp cài đặt pha chuẩn bị dữ liệu `[Y | A]` cho bộ chọn thuật toán bằng LLM

Gói `llm_selector/` cùng hai script `experiments/run_prep_phase.py` và `experiments/build_llm_prompt.py` sinh tập `550` mẫu huấn luyện `[Y | A]` cho bài toán dùng LLM chọn thuật toán tổng hợp mô hình trong Học liên kết.

## 1. Phạm vi 6 thuật toán và nguyên tắc giữ nguyên tín hiệu gốc

Pha chuẩn bị hiện giới hạn ở `6` thuật toán thuộc ba trục `T1`, `T2` và `T3`, là nhóm mà client trực tiếp tính tín hiệu thống kê hoặc tín hiệu đạo hàm/mất mát cục bộ rồi gửi kèm lên server theo đúng công thức trong bài báo gốc:

| Chỉ số | Thuật toán | Trục | Tín hiệu hàng `Y_m` tại cuối Vòng 1 (`k = 10` chiều) |
| :---: | :--- | :---: | :--- |
| `1` | `FedDisco` | `T1` | Độ lệch phân phối nhãn chuẩn L1 $d_k = \sum_c \|p_{k,c} - p_c\|$ (`moon_mu = 0.0` để tách riêng phép gộp server) |
| `2` | `FedImp` | `T1` | Entropy nhãn Shannon chuẩn hóa $S_k = -\sum_c p_{k,c} \ln(p_{k,c}) / \ln(C)$ |
| `3` | `FedLA` | `T1` | Tổng tỷ phần đóng góp theo từng lớp $W(c_k) = \sum_{j=1}^C S(c_k, l_j) / \sum_i S(c_i, l_j)$ |
| `4` | `FedGBE` | `T2` | Độ bất đồng biên tổng quát hóa Hellinger-JSD $\eta_k$ tính trên mô hình khởi tạo $w_0$ |
| `5` | `FedA2W` | `T2` | Giá trị `train_loss` Cross-Entropy trung bình của client sau khi train cục bộ ở Vòng 1 |
| `6` | `FedAAW` | `T3` | Bình phương chuẩn gradient toàn tập trước bước cập nhật SGD $\|\nabla F_k(w_0)\|_2^2$ |

Các thuật toán thuộc `T4`, `T5` và `T6` (`FedAWARE`, `FedAWA`, `FedMGDA+`, `RegSimAgg`, `FedCW`, `ShapFed-WA`) có phía client giống hệt `FedAvg` (chỉ chạy SGD cục bộ và gửi bộ trọng số $w_k$ lên server, mọi ma trận Gram hoặc khoảng cách đám mây đều tính ở server). Nhóm này được tách sang giai đoạn nghiên cứu riêng để không phải đặt thêm đại lượng đại diện nằm ngoài bài báo gốc.

## 2. Cấu trúc một vòng giao tiếp (Round) và điều kiện dừng sớm

Lưới dữ liệu gồm `11` hàm chia trong `PARTITION_LIST` nhân với `5` hàm biến đổi trong `TRANSFORM_LIST` (`55` tổ hợp). Mỗi tổ hợp chạy trên `10` seed cố định (`42, 101, 202, 303, 404, 505, 606, 707, 808, 909`), tạo thành `550` mẫu độc lập trên tập CIFAR-10 với `K = 10` client và mạng `ResNet20`. Tại mỗi client, dữ liệu sau khi chia và biến đổi được tách cố định `80%` cho `trainloader` và `20%` cho `valloader`.

Với một thuật toán tổng hợp $X_m$, một vòng giao tiếp `r` (`1 <= r <= max_rounds`, mặc định `max_rounds = 30`) gồm ba bước nối tiếp:
1. Server phát bộ trọng số toàn cục hiện tại $w_{\text{global}}^{(r-1)}$ xuống cả `10` client.
2. Từng client nạp $w_{\text{global}}^{(r-1)}$, huấn luyện SGD cục bộ `3` epoch (`batch_size = 256`, `momentum = 0.9`, `weight_decay = 5e-4`, lịch giảm `lr` cosine từ `0.05` về `0.001`) rồi gửi trọng số mới $w_k^{(r)}$ cùng tín hiệu cần thiết lên server.
3. Server dùng `strategy.aggregate_train` của thuật toán $X_m$ gộp `10` bộ trọng số thành $w_{\text{global}}^{(r)}$. Ngay sau đó, mô hình $w_{\text{global}}^{(r)}$ được đánh giá trên `valloader` của từng client để lấy vector độ chính xác `client_accs` (`10` chiều) và trung bình cộng `mean_acc`.

Thuật toán $X_m$ dừng sớm khi `mean_acc` không cải thiện thêm quá `1e-6` trong `patience = 5` vòng liên tiếp. Giá trị `mean_acc` tại vòng đạt đỉnh (`best_round`) được ghi vào phần tử $A_m$ của vector kết quả `A = [A_1, ..., A_6]`. Thuật toán có $A_m$ lớn nhất là nhãn đích `best_algo_id` của mẫu dữ liệu đó.

## 3. Cơ chế chạy gộp Vòng 1 để trích xuất `Y` trước khi rẽ nhánh 6 thuật toán

Khi đọc log thực thi, mỗi worker luôn in dòng `Round 1 & matrix Y (6x10) extracted` trước, rồi mới chạy lần lượt `Algo 01/06 (FedDisco)` đến `Algo 06/06 (FedAAW)`. Cách tổ chức này dựa trên hai tính chất của bài toán:

```mermaid
flowchart TD
    Init["Khởi tạo mô hình gốc w_0 theo seed và chia dữ liệu cho 10 client"] --> R1["Vòng 1 phía client (chạy 1 lần): tính Y4, Y6 trên w_0, train 3 epoch thu Y5 và w_k^(1), ghép Y1..Y3 để chốt Y (6x10)"]
    R1 --> A1["Nhánh 1 (FedDisco): gộp Vòng 1 bằng Y1, train riêng từ Vòng 2 tới khi patience=5 -> A_1"]
    R1 --> A2["Nhánh 2..5 (FedImp, FedLA, FedGBE, FedA2W): gộp Vòng 1 theo công thức riêng, train từ Vòng 2 -> A_2..A_5"]
    R1 --> A6["Nhánh 6 (FedAAW): gộp Vòng 1 bằng Y6, train riêng từ Vòng 2 tới khi patience=5 -> A_6"]
```

Thứ nhất, tại Vòng 1, cả `6` thuật toán đều xuất phát từ cùng bộ trọng số khởi tạo $w_0$ (khóa theo `seed`), cùng dữ liệu trên `10` client và cùng quy trình train cục bộ `3` epoch SGD với hàm mất mát Cross-Entropy. Sự khác biệt giữa `6` thuật toán chỉ bắt đầu xuất hiện ở cuối Vòng 1, khi server của mỗi thuật toán dùng công thức tỷ trọng riêng để gộp $\{w_1^{(1)}, \dots, w_{10}^{(1)}\}$ thành `6` mô hình toàn cục $w_{\text{global}}^{(1)}$ khác nhau cho Vòng 2. Nếu chạy tách rời từ Vòng 1 cho từng thuật toán, `10` client sẽ phải lặp lại đúng một phép huấn luyện Vòng 1 giống hệt nhau tới `6` lần.

Thứ hai, theo thiết kế bài toán chọn thuật toán cho LLM, ma trận tín hiệu đầu vào `Y` chỉ được phép ghi nhận ở cuối Vòng 1.

Vì vậy, `generate_prep_sample` trong `llm_selector/prep_runner.py` tách quy trình của mỗi mẫu thành hai bước rõ ràng:

1. Chạy hàm `run_round1_and_extract_signals` (`llm_selector/signal_extractor.py`) đúng một lần trên `initial_sd`:
   - Ghi nhận `Y1`, `Y2`, `Y3` từ thống kê nhãn cục bộ của `10` client.
   - Nạp `initial_sd` ($w_0$) để đo $\eta_k$ (`Y4`) và $\|\nabla F_k(w_0)\|_2^2$ (`Y6`) trước khi cập nhật trọng số.
   - Đặt seed cục bộ `seed * 1000 + cid`, chạy `3` epoch SGD để thu `train_loss` (`Y5`) và lưu bộ trọng số sau Vòng 1 của cả `10` client vào `round1_records`.
   - Đóng băng ma trận `Y = [Y1, Y2, Y3, Y4, Y5, Y6]` (`6 x 10`).
2. Chạy vòng lặp qua `6` thuật toán trong `_run_single_algorithm`:
   - Ở `srv_round == 1`, hàm lấy trực tiếp `state_dict` và `metrics` trong `round1_records` đưa vào `strategy.aggregate_train(1, replies)` của thuật toán đang xét để sinh ra $w_{\text{global}}^{(1)}$ riêng của thuật toán đó, bỏ qua bước train lại Vòng 1.
   - Từ `srv_round == 2` cho đến khi chạm `patience = 5`, các client mới train nhánh riêng trên $w_{\text{global}}^{(r-1)}$ của từng thuật toán. Ở các vòng `r >= 2`, client vẫn gửi metric nội bộ (`discrepancy`, `label_entropy`, `label_counts`, `bound_disagreement`, `train_loss`, `grad_norm_sq`) cho server để thuật toán tính tỷ trọng gộp của vòng `r`, nhưng ma trận `Y` của mẫu không bao giờ bị ghi đè hay cộng dồn thêm.

Kết quả thu được khớp hoàn toàn về mặt toán học với việc chạy độc lập từng thuật toán từ đầu, đồng thời tiết kiệm `5` lần chi phí huấn luyện và tính đạo hàm ở Vòng 1 trên mỗi mẫu.

## 4. Tối ưu thông lượng GPU đa worker và checkpoint 2 tầng

Mạng `ResNet20` chỉ có khoảng `0.27M` tham số nên một tiến trình Python đơn lẻ không lấp đầy được nhân tính toán của các GPU như A100 hoặc L4. Bộ chạy trong `llm_selector/` xử lý nút thắt này ở cả tầng toán tử CUDA, tầng đa tiến trình và tầng ghi checkpoint.

### 4.1. Nạp sẵn tensor lên VRAM, gộp trọn vòng trên GPU và đánh giá gộp một lượt

Toàn bộ tensor ảnh sau biến đổi của `10` client được đặt sẵn trên VRAM trong `FastTensorLoader` (`llm_selector/signal_extractor.py`), thực hiện `index_select` một lần đầu mỗi epoch trên GPU rồi cắt lát liên tiếp không sao chép. Trong `fast_train_ce` (`llm_selector/fast_ops.py`), bộ tối ưu `SGD` bật `foreach=True` để cập nhật đa tensor trong một nhân CUDA, cộng dồn loss trên một scalar tensor nằm trên GPU và chỉ gọi `.item()` một lần khi kết thúc đủ `3` epoch. Trên các GPU hỗ trợ `bfloat16` (A100, L4), vòng lặp tự bật `torch.amp.autocast("cuda", dtype=torch.bfloat16)`.

Ở bước tổng hợp mỗi vòng trong `_run_single_algorithm` (`llm_selector/prep_runner.py`), trọng số mô hình của các client được giữ nguyên trên VRAM thông qua `torch._foreach_copy_` và `torch._foreach_add_` thay vì chép qua lại CPU và tuần tự hóa `ArrayRecord`. Hàm `strategy.aggregate_train` gốc của từng thuật toán vẫn được gọi trên hệ vector cơ sở đơn vị để lấy chính xác vector tỷ trọng chuẩn hóa `[w_0, ..., w_{k-1}]`. Tập `valloader` của cả `10` client cũng được ghép sẵn một lần thành một tensor liên tục trên VRAM để `fast_eval_packed_clients` đánh giá toàn bộ `10` client trong một lượt forward lớn (`batch_size = 2048`) với đúng một lần đồng bộ kết quả về CPU.

### 4.2. Đa tiến trình song song kết hợp NVIDIA CUDA MPS (`--workers auto`)

Tổng `550` mẫu được chia đều cho `5` notebook trong `experiments/colab_sessions/` (`11` combo x `10` seed = `110` mẫu mỗi session). Khi khởi động trên Linux GPU, `experiments/run_prep_phase.py` tự kiểm tra và bật dịch vụ `nvidia-cuda-mps-control -d` (CUDA Multi-Process Service, có bước chạy thử tự động và quay lui an toàn nếu container không cho phép) để gộp luồng CUDA của các tiến trình con vào chung một ngữ cảnh phần cứng trên GPU. Số lượng worker mặc định (`--workers auto`) được căn theo số nhân CPU vật lý và dung lượng VRAM (`6` worker trên A100 12-vCPU, `4` đến `6` worker trên L4, `2` đến `4` worker trên T4) nhằm tránh tranh chấp siêu phân luồng CPU.

### 4.3. Checkpoint 2 tầng đồng bộ trực tiếp lên Google Drive

Để bảo toàn tiến trình khi phiên Colab bị ngắt mà không bị nghẽn tốc độ ghi qua Google Drive FUSE, mỗi worker tách dữ liệu tạm thành hai file riêng:
1. Ngay sau khi trích xuất xong Vòng 1 của mẫu đang chạy, worker ghi một lần file `checkpoints/session_i_w{wid}_partial.pt` chứa `initial_sd`, `Y_full` và `round1_records`.
2. Sau mỗi thuật toán hoàn thành (`1/6 .. 6/6`), worker chỉ ghi đè nguyên tử file JSON nhẹ `checkpoints/session_i_w{wid}_partial.algos.json` (vài KB) thay vì lưu lại file `.pt` nặng `12 MB`.
3. Khi xong đủ `6/6` thuật toán của một mẫu, tiến trình cha nối thêm một dòng vào `session_i.jsonl` kèm `os.fsync()`, cập nhật `checkpoints/session_i_progress.json` và xóa cặp file tạm `_partial` của mẫu đó. Khi chạy lại cùng lệnh sau sự cố mất kết nối, bộ chạy tự bỏ qua các mẫu đã hoàn tất trong `session_i.jsonl` và chạy nối tiếp từ thuật toán đang dở trong `.algos.json`.
