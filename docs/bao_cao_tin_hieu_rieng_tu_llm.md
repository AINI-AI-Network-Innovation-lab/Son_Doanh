# Báo cáo kỹ thuật: Kiểm toán ma trận `Y` cũ và thiết kế bộ tín hiệu dữ liệu cục bộ bảo đảm riêng tư cho bộ chọn thuật toán FL bằng LLM

Báo cáo này đánh giá trực tiếp tính riêng tư và khả năng đại diện dữ liệu của ma trận tín hiệu Vòng 1 cũ `Y = [Y1..Y6]` (kèm `client_label_counts`), đồng thời trình bày thiết kế và kết quả kiểm chứng bộ 15 tín hiệu đặc trưng dữ liệu cục bộ `data_signals` tính ngay tại thời điểm $t = 0$ trên toàn bộ **550 mẫu thực nghiệm** (`55` tổ hợp Non-IID $\times$ `10` hạt giống ngẫu nhiên `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`, quy mô `K = 10` client trên CIFAR-10 với mạng `ResNet-20`). Toàn bộ số liệu dưới đây được trích xuất từ tập kết quả hợp nhất chuẩn `results/raw_runs/t123_sessions/session_1..5.jsonl` (`550 / 550` mẫu cho nhóm `T1..T3`) và `results/raw_runs/all12_550.jsonl` (`550 / 550` mẫu cho nhóm `T4..T6`), đối chiếu trực tiếp với `results/signal_validation_550.json` và `results/data_signal_and_accuracy_labels_summary.json`.

---

## 1. Kiểm toán ma trận `Y` cũ (`Y1..Y6`): Có nên giữ nguyên `Y` làm đầu vào cho LLM không?

**Kết luận thiết kế:** **KHÔNG** đưa nguyên ma trận `Y` cũ (`Y1..Y6` kèm bảng đếm lớp `client_label_counts`) vào làm đầu vào cho LLM.

Quyết định này dựa trên ba bằng chứng định lượng rút ra từ `5,500` silo dữ liệu cục bộ (`55,000` ô đếm mẫu theo lớp) trên lưới 550 mẫu: vi phạm quyền riêng tư phân phối nhãn ở `client_label_counts` và `Y3`, nhiễu khởi tạo ngẫu nhiên lấn át tín hiệu dữ liệu ở `Y4` và `Y6` tại $w_0$, và điểm mù hoàn toàn trước các biến đổi miền ảnh ở cả 6 hàng `Y1..Y6`.

### 1.1. Phân tích chi tiết từng hàng trong `Y` cũ trên 550 mẫu thực nghiệm

1. **`client_label_counts` ($s_k$) và `Y3` (`FedLA` $W(c_k)$): Vi phạm tính riêng tư phân phối nhãn.**
   Theo công thức gốc của thuật toán `FedLA` (Alg. 1), điểm đóng góp nhãn của máy trạm $k$ là:
   $$W(c_k) = \sum_{j:\, S(l_j) > 0} \frac{S(c_k, l_j)}{S(l_j)}, \quad S(l_j) = \sum_{i=1}^{K} S(c_i, l_j)$$
   Để server tính được $W(c_k)$, từng client phải gửi nguyên vector đếm số mẫu từng lớp $s_k = [n_{k,0}, \dots, n_{k,C-1}]$ lên server. Kiểm toán trên toàn bộ 550 mẫu cho thấy việc gửi $s_k$ làm lộ `100.0%` (`275 / 275`) phép thử hoán vị tên lớp, phơi bày trực tiếp **`587` ô ca hiếm đơn lẻ ($n_{k,c} = 1$)**, **`1,424` ô hiện diện hiếm ($1 \le n_{k,c} \le 4$) xuất hiện trong `243 / 550` mẫu (`44.2%`)**, và **`13,995` ô khuyết lớp tuyệt đối ($n_{k,c} = 0$)**. Trong kịch bản `rare_class_isolated` (ví dụ tại `seed = 42`), bảng đếm này chỉ thẳng `client 0` nắm `100%` số mẫu của lớp `5` (`1,000` mẫu) và `client 1` nắm `100%` số mẫu của lớp `6` (`1,000` mẫu). Xét thêm về giá trị thông tin đối với LLM, trung bình cộng của `Y3` qua $K = 10$ client luôn bằng hằng số đại số $C / K = 1.000000$ ($\text{std} = 0.0$) mỗi khi toàn mạng có đủ 10 lớp, và hoàn toàn không phản ứng với 4 phép biến đổi miền ảnh ($F_{\text{4-img}} = 0.0$).

2. **`Y4` (`FedGBE` $\eta_k$ trên $w_0$) và `Y6` (`FedAAW` $\|\nabla F_k(w_0)\|_2^2$ trên $w_0$): Nhiễu trọng số ngẫu nhiên ở đầu Vòng 1, không đại diện cho dữ liệu.**
   Ở thời điểm bắt đầu Vòng 1, mô hình toàn cục $w_0$ chỉ chứa các trọng số khởi tạo ngẫu nhiên theo seed mà chưa học bất kỳ đặc trưng nào của dữ liệu.
   - Với `Y4` (độ bất đồng cận tổng quát hóa Hellinger $\eta_k$ từ hàm mất mát JSD trên $w_0$), phân tách phương sai trên 550 mẫu chứng minh tới **`64.04%` tổng phương sai của $\bar{\eta}$ là nhiễu khởi tạo ngẫu nhiên giữa các seed** ($\text{seed\_noise\_ratio} = 0.6404$, tỷ số tín hiệu tổ hợp trên nhiễu seed chỉ đạt $\text{SNR} = 0.56$). Trên 4 phép biến đổi miền ảnh (`identity`, `gaussian_noise_graded`, `rotation_clusters`, `brightness_contrast_shift`), thống kê ANOVA của `Y4` sụp xuống $F_{\text{4-img}} = 0.0026$ ($p = 0.9998$), với độ lệch tối đa giữa ảnh xoay góc và ảnh gốc chỉ `0.00056`.
   - Với `Y6` (bình phương chuẩn gradient toàn batch $\|\nabla F_k(w_0)\|_2^2$ trước bước SGD đầu tiên), thống kê ANOVA trên 4 phép biến đổi miền ảnh chỉ đạt $F_{\text{4-img}} = 0.0234$ ($p = 0.9951$, độ lệch giữa ảnh xoay và ảnh gốc chỉ `0.00393`). Ngay trên tổ hợp chuẩn sạch `balanced_iid__identity` mà phân phối dữ liệu giữa 10 seed hoàn toàn đồng nhất, hệ số biến thiên qua các seed của `Y6` vẫn lên tới $\text{CV} = 0.2209$ (cao gấp `387` lần `mu_luminance` với $\text{CV} = 0.00057$ và gấp `206` lần `r_hf_noise` với $\text{CV} = 0.00107$).

3. **`Y1` (`FedDisco` $d_k$) và `Y2` (`FedImp` $S_k$): An toàn riêng tư và hữu ích cho lệch nhãn, nhưng mù miền ảnh và sập bẫy nhiễu nhãn.**
   `Y1` ($d_k = \sum_{c=1}^{C} |q_{k,c} - 1/C|$) và `Y2` ($S_k = -\frac{1}{\ln C}\sum_{c} q_{k,c}\ln q_{k,c}$) đều là các đại lượng vô hướng bất biến với mọi phép đổi tên lớp, bảo vệ tốt định danh lớp và tách mạnh 11 phương pháp chia dữ liệu ($F_{\text{11-part}} = 2619.37$ và $1037.26$). Phần thông tin cốt lõi này được kế thừa trực tiếp vào nhánh `1B` của bộ tín hiệu mới (`S_entropy` và khoảng cách Hellinger `HD_uniform`). Tuy vậy, hai vô hướng nhãn này hoàn toàn không nhìn thấy điểm ảnh $X_k$: cả `Y1` và `Y2` đều có **$F_{\text{4-img}} = 0.0$ tuyệt đối** (sai khác `0.0` giữa 4 phép biến đổi miền ảnh), khiến độ chính xác phân loại 4 biến đổi ảnh khi chỉ dùng `(Y1, Y2)` rơi đúng về mức đoán ngẫu nhiên **`25.00%`**. Trên kịch bản `heterogeneous_label_noise` (lật ngẫu nhiên 30% nhãn trên 40% số máy), các máy bị nhiễu trên nền `balanced_iid` vẫn giữ $S_k = 0.99954$ (sát hệt mức sạch $0.99957$), đánh lừa các bộ chọn chỉ nhìn phân phối nhãn. Khi dùng riêng cặp `(Y1, Y2)` để phân loại 11 cách chia dữ liệu, điểm `F1` trên `classwise_dirichlet` cũng tụt xuống chỉ còn `0.0909` do thiếu tín hiệu quy mô mẫu hiệu dụng.

4. **`Y5` (`FedA2W` `train_loss` cuối Vòng 1): Tốn chi phí huấn luyện GPU, lệ thuộc siêu tham số và vẫn mù miền ảnh.**
   `Y5` không tiết lộ tên lớp nhưng bắt buộc tất cả client phải hoàn tất Vòng 1 huấn luyện SGD trên GPU. Giá trị `train_loss` thay đổi mạnh theo kiến trúc mạng (`ResNet-20` hay mạng khác), tốc độ học `lr`, kích thước batch và số `local_epochs`. Dù đã tiêu tốn một vòng huấn luyện đầy đủ, `Y5` vẫn không phân biệt được 4 phép biến đổi miền ảnh trên lưới 550 mẫu ($F_{\text{4-img}} = 0.0821, p = 0.9698$), trong khi bộ tín hiệu không mô hình tại $t = 0$ tách trọn 4 biến đổi này với độ chính xác **`100.00%`**.

### 1.2. Bảng tổng hợp kiểm toán định lượng `client_label_counts` và `Y1..Y6` (550 mẫu)

| Thành phần cũ | Thuật toán gốc | Tính tại $t=0$ (Không model)? | An toàn riêng tư? | ANOVA $F_{\text{11-part}}$ (mean / std) | ANOVA $F_{\text{4-img}}$ (4 biến đổi ảnh) | Tỷ lệ nhiễu seed / Ghi chú thực nghiệm trên 550 mẫu | Quyết định cho đầu vào LLM |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `client_label_counts` ($s_k$) | Meta / `FedLA` | Có | **Không** | Trực tiếp | `0.0` | Lộ `100%` tên lớp, `587` ô $n_{k,c}=1$ và `1,424` ô hiếm $1..4$ (`44.2%` số mẫu) | **Loại bỏ hoàn toàn** |
| `Y1` ($d_k$ L1 discrepancy) | `FedDisco` | Có | Có | `2619.37` / `544.32` | **`0.0000`** ($p = 1.0$) | Nhiễu seed thấp (`0.66%`), mù miền ảnh, bị lừa bởi nhiễu lật nhãn | Thay bằng `HD_uniform` + nhánh `1B` mở rộng |
| `Y2` ($S_k$ Shannon entropy) | `FedImp` | Có | Có | `1037.26` / `334.80` | **`0.0000`** ($p = 1.0$) | Nhiễu seed thấp (`1.29%`), mù miền ảnh, cao giả `0.99954` khi nhiễu nhãn | **Giữ trong nhánh `1B`** (`S_entropy`) |
| `Y3` ($W(c_k)$ label share) | `FedLA` | Có | **Không** | `0.80` / `1016.35` | **`0.0000`** ($p = 1.0$) | Cần tải $s_k$ thô lên server; `mean(Y3) = 1.000000` cố định ở mọi mẫu đủ lớp | **Loại bỏ** (thay bằng `label_peer_align` ẩn danh) |
| `Y4` ($\eta_k$ trên $w_0$) | `FedGBE` | Không (cần $w_0$) | Có | `27.56` / `121.26` | **`0.0026`** ($p = 0.9998$) | **`64.04%` phương sai là nhiễu khởi tạo $w_0$** ($\text{SNR} = 0.56$), mù xoay ảnh | **Loại bỏ** |
| `Y5` (`train_loss` Vòng 1) | `FedA2W` | Không (cần SGD) | Có | `586.17` / `61.54` | **`0.0821`** ($p = 0.9698$) | Tốn 1 vòng huấn luyện GPU, phụ thuộc `ResNet-20`, `lr`, `epochs`, mù miền ảnh | **Loại bỏ** (thay bằng nhánh `1C` + `1D` ở $t=0$) |
| `Y6` ($\|\nabla F_k(w_0)\|_2^2$) | `FedAAW` | Không (cần $w_0$) | Có | `480.94` / `292.82` | **`0.0234`** ($p = 0.9951$) | Biến thiên $w_0$ cao ($\text{CV} = 0.2209$ trên IID sạch), mù xoay `90°/180°/270°` | **Loại bỏ** |

---

## 2. Kiến trúc tách bạch Đầu vào riêng tư (`data_signals`) và Không gian lựa chọn 12 thuật toán (`T1..T6`)

Loại bỏ các hàng rò rỉ hoặc nhiễu trong `Y` ở phía **đầu vào** hoàn toàn không làm thu hẹp số lượng thuật toán mà LLM được quyền chọn ở phía **đầu ra**. Hệ thống tách bạch rõ hai tầng:

```
[Tại mỗi Client k ở thời điểm t = 0, trước mọi vòng huấn luyện]
   D_k = {(x_i, y_i)}  --->  Trích xuất nội bộ (không cần w_0, giữ kín s_k)
                       --->  Gửi vô hướng bất biến hoán vị + phác thảo ẩn danh (Haar Q, DP-RFF)
                                         |
                                         v
[ĐẦU VÀO CỦA LLM]
   Ma trận tín hiệu riêng tư data_signals [15 x K] và bản tóm tắt data_signals_summary
   + Mô tả cơ chế toán học & sở trường dữ liệu của đủ 12 thuật toán (T1..T6)
   + Các ví dụ đối chiếu thực nghiệm [data_signals_summary | accuracy_mean(1..12)]
                                         |
                                         v
[KHÔNG GIAN LỰA CHỌN & NHÃN MỤC TIÊU CỦA LLM: ĐỦ 12 THUẬT TOÁN (1..12)]
   - Nhóm T1 (Phân phối nhãn):      1. FedDisco | 2. FedImp | 3. FedLA
   - Nhóm T2 (Hàm mất mát):         4. FedGBE   | 5. FedA2W
   - Nhóm T3 (Chuẩn gradient):      6. FedAAW
   - Nhóm T4 (Căn chỉnh cập nhật):  7. FedAWARE | 8. FedAWA | 9. FedMGDA+
   - Nhóm T5 (Đám mây tham số):    10. RegSimAgg| 11. FedCW
   - Nhóm T6 (Hình học lớp cuối):  12. ShapFed-WA
```

### Nguyên tắc vận hành với nhóm `T4`, `T5`, `T6` và `FedLA`
- **Tại thời điểm chọn thuật toán ($t = 0$):** Các thuật toán nhóm `T4` (`FedAWARE`, `FedAWA`, `FedMGDA+`), `T5` (`RegSimAgg`, `FedCW`) và `T6` (`ShapFed-WA`) cho client chạy SGD cục bộ tiêu chuẩn rồi mới đo hình học vector cập nhật, khoảng cách tham số $L_1/L_2$ hoặc độ tương đồng cosine của tầng phân loại cuối ngay tại server. Do đó, các thuật toán này **không gửi và không cần tín hiệu đầu vào riêng cho LLM ở $t = 0$**.
- **Trong quá trình học ánh xạ và suy luận của LLM:** LLM nhận đầu vào là `data_signals` (đặc tả bản chất dữ liệu Non-IID của bài toán hiện tại), kết hợp với bản mô tả cơ chế gộp của cả 12 thuật toán và vector độ chính xác hội tụ thực tế `accuracy_mean = [A_1, ..., A_12]` trên 550 mẫu để dự đoán thuật toán nào trong `1..12` sẽ hội tụ tốt nhất trên cấu trúc dữ liệu đó. Khi một thuật toán được LLM chọn để chạy FL thực tế, vòng lặp FL của thuật toán đó mới vận hành theo đúng bài báo gốc của nó.
- **Bằng chứng thực nghiệm từ 550 mẫu:** Giữ đủ cả 12 thuật toán là yêu cầu bắt buộc để đạt hiệu năng cao. Trên 550 mẫu, nhóm `T1..T3` thắng ở `330 / 550` mẫu (`60.00%`), trong khi nhóm hình học server `T4..T6` vượt qua toàn bộ 6 thuật toán `T1..T3` ở **`219 / 550` mẫu (`39.82%`)** (và `1` mẫu hòa). Riêng `RegSimAgg` (`#10`, nhóm `T5`) đứng số 1 toàn bảng về số lần thắng Top-1 (`90 / 550` mẫu, `16.36%`), `ShapFed-WA` (`#12`, nhóm `T6`) thắng `58` mẫu (`10.55%`), `FedAWA` (`#8`, nhóm `T4`) đứng thứ 2 toàn bảng về độ chính xác trung bình (`55.20%`) và dẫn đầu trên `brightness_contrast_shift` (`62.92%`) cùng `left_tail_overfit` (`52.75%`), còn `FedAWARE` (`#7`, nhóm `T4`) đạt độ chính xác trung bình cao nhất trên bài toán khó nhất `pathological_k2` (`25.96%`). Gộp đủ 12 thuật toán nâng trần Oracle lên **`59.95%`**, cao hơn **`+4.45` điểm phần trăm** so với chọn cố định thuật toán trung bình tốt nhất (`#5 FedA2W`, `55.50%`).

---

## 3. Bộ 15 tín hiệu dữ liệu cục bộ bảo đảm riêng tư (`data_signals` qua 4 nhánh `1A..1D`)

Mô-đun `llm_selector/client_signals.py` rút trích ma trận `data_signals` kích thước `[15, K]` trực tiếp trên tập huấn luyện cục bộ sau biến đổi `(tr_imgs in [0, 1], tr_lbls)` của từng client tại $t = 0$. Trong 15 tín hiệu, **9 tín hiệu hoàn toàn không dùng nhãn** (`1A-1, 1A-2` và `1C-1..1C-7`), và **6 tín hiệu có dùng nhãn đều bất biến tuyệt đối với mọi phép hoán vị tên lớp** (`1B-1..1B-5` và `1D-1`).

### 3.1. Bảng đặc tả toán học, cận độ nhạy DP và thống kê thực nghiệm 550 mẫu

*(Ký hiệu $\Delta_1, \Delta_2, \Delta_F$ là độ nhạy vi phân riêng tư cấp mẫu đơn khi thêm hoặc bớt 1 mẫu tại client có quy mô $n_k$; giá trị số minh họa ở $n_k = 4,000$ nằm trong ngoặc).*

| Mã | Tên tín hiệu (`SIGNAL_NAMES`) | Nhánh | Cần nhãn? | Miền giá trị | Công thức toán học | Cận độ nhạy DP ($\Delta$ tại $n_k = 4000$) | Thống kê 550 mẫu (`Mean ± Std`) | $F_{\text{11-part}}$ / $F_{\text{4-img}}$ |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| `1A-1` | `log_n_eff` | `1A` | Không | `[0, ~1.27]` | $\frac{\ln(1 + n_{\text{eff},k})}{\ln(1 + 5000)}$, $n_{\text{eff},k} = \|\text{unique}(\text{MeanHash}_{8\times 8}(X_k))\|$ | $\Delta_1(n_{\text{eff}}) \le 2$; $\Delta_1 \le \frac{2}{(n_{\text{eff},k}+1)\ln 5001}$ (`5.9e-5`) | `0.9426 ± 0.1020` | `1582.88` (std `1732.92`) / `0.00` |
| `1A-2` | `r_dup` | `1A` | Không | `[0, 1]` | $1 - \frac{n_{\text{eff},k}}{n_k}$ | $\Delta_1 \le \frac{2}{n_k}$ (`5.0e-4`) | `0.0052 ± 0.0060` | `32.62` (std `101.77`) / `8.50` |
| `1B-1` | `S_entropy` | `1B` | Có | `[0, 1]` | $-\frac{1}{\ln C}\sum_{c:\, q_{k,c}>0} q_{k,c}\ln q_{k,c}$ | $\Delta_1 \le \frac{2\ln n_k}{n_k \ln C}$ (`1.8e-3`) | `0.6773 ± 0.2883` | `1037.26` / `0.00` |
| `1B-2` | `HD_uniform` | `1B` | Có | `[0, 1]` | $\frac{1}{\sqrt{2}}\|\sqrt{q_k} - \sqrt{u}\|_2$, $u = \frac{1}{C}\mathbf{1}_C$ | $\Delta_1 \le \sqrt{\frac{2}{n_k}}$ (`2.24e-2`) | `0.4077 ± 0.2694` | `1759.94` / `0.00` |
| `1B-3` | `m_missing_tau5` | `1B` | Có | `[0, 1]` | $\frac{1}{C}\sum_{c=1}^{C} \mathbb{I}[n_{k,c} < 5]$ | $\Delta_1 \le \frac{1}{C}$ chỉ tại biên $n_{k,c} \in \{4,5\}$, bằng `0` nơi khác | `0.2803 ± 0.3154` | `550.67` / `0.00` |
| `1B-4` | `log_IR_capped` | `1B` | Có | `[0, 1]` | $\frac{1}{6}\min\!\left(\ln\frac{\max_{n\ge 5} n_{k,c}}{\min_{n\ge 5} n_{k,c}},\, 6.0\right)$ | $\Delta_1 \le \frac{\ln(6/5)}{6.0} \approx 0.0304$ | `0.3286 ± 0.3491` | `1222.87` / `0.00` |
| `1B-5` | `label_peer_align` | `1B` | Có | `[-1, 1]` | $\frac{1}{K-1}\sum_{j \ne k}\cos(Q(q_k - u), Q(q_j - u))$, $Q \in O(C)$ Haar bí mật | $\Delta_2(\tilde{q}_k) = \frac{\sqrt{2}}{n_k}$ (`3.54e-4`) | `-0.0274 ± 0.2478` | **`4632.74`** / `0.00` |
| `1C-1` | `mu_luminance` | `1C` | Không | `[0, 1]` | $\mathbb{E}[X_k]$ | $\Delta_1 \le \frac{1}{n_k}$ (`2.5e-4`) | `0.4720 ± 0.0416` | `5.94` / `8.27` (std `417.18`) |
| `1C-2` | `sigma_contrast` | `1C` | Không | `[0, 0.5]` | $\text{Std}[X_k]$ | $\Delta_1(\text{Var}) \le \frac{1}{n_k}$ (`2.5e-4`) | `0.2510 ± 0.0196` | `5.07` / `745.83` |
| `1C-3` | `r_clip_sat` | `1C` | Không | `[0, 1]` | $\mathbb{E}[\mathbb{I}[X_k \le 0.01 \lor X_k \ge 0.99]]$ | $\Delta_1 \le \frac{1}{n_k}$ (`2.5e-4`) | `0.0356 ± 0.0289` | `0.04` / **`4587.29`** |
| `1C-4` | `r_hf_noise` | `1C` | Không | `[0, 2]` | $\min\!\left(\frac{0.5(\mathbb{E}[dx^2] + \mathbb{E}[dy^2])}{\text{Var}(X_k) + 10^{-8}},\, 2.0\right)$ | $\Delta_1 \le \frac{2}{n_k}$ (`5.0e-4`) | `0.1907 ± 0.1202` | `0.08` / **`47290.87`** |
| `1C-5` | `edge_anisotropy` | `1C` | Không | `[-1, 1]` | $\frac{\mathbb{E}[dx^2] - \mathbb{E}[dy^2]}{\mathbb{E}[dx^2] + \mathbb{E}[dy^2] + 10^{-8}}$ | $\Delta_1 \le \frac{2}{n_k}$ trên tử số chuẩn hóa (`5.0e-4`) | `-0.0500 ± 0.0807` | `1.60` / `270.62` |
| `1C-6` | `vendi_diversity` | `1C` | Không | `[0, 1]` | $\frac{\ln(\text{VS}_k)}{\ln 20}$, $\text{VS}_k = \exp(-\sum_{j=1}^{20}\lambda_j\ln\lambda_j)$ | $\Delta_F(C_k) \le \frac{2}{n_k}$ (`5.0e-4`) | `0.6180 ± 0.0533` | `12.22` / `375.05` (std `387.25`) |
| `1C-7` | `feat_mmd_peer` | `1C` | Không | `[0, 2]` | $\frac{1}{K-1}\sum_{j \ne k}\|\psi_k - \psi_j\|_2$, $\psi_k \in \mathbb{R}^{32}$ từ `2x2` 20-D DP-RFF | $\Delta_2(\psi_k) = \frac{2}{n_k}$ tuyệt đối (`5.0e-4`) | `0.1880 ± 0.0918` | `55.76` (`309.65` ở ID) / `105.34` |
| `1D-1` | `r_knn_disagree` | `1D` | Có | `[0, 1]` | $\frac{1}{n_s}\sum_{i=1}^{n_s}\frac{1}{k}\sum_{j \in \mathcal{N}_k(\phi(x_i))} \mathbb{I}[y_j \ne y_i]$ ($k=5$) | $\Delta_1 \le \frac{2(r_{\max}+1)}{n_k}$ (`~3.0e-3`) | `0.5417 ± 0.2155` | `547.29` / `0.01` ($F_{\text{5-tf}} = 7.36$) |

### 3.2. Ý nghĩa vật lý và cơ chế bảo vệ riêng tư theo từng nhánh

- **Nhánh `1A` (Quy mô hiệu dụng và khử trùng lặp không nhãn):** Thay vì tin mù quáng vào số dòng dữ liệu $n_k$, mỗi client rút ảnh xám `8x8` qua `avg_pool2d` để tạo mã băm cảm nhận 64-bit (`MeanHash_8x8`) và đếm số mẫu phân biệt thực tế $n_{\text{eff}, k}$. Đại lượng `log_n_eff` giữ đồng thời thông tin quy mô tuyệt đối (nhận diện ngay các máy tí hon $n_k = 32$ trong `left_tail_overfit`, nơi `log_n_eff` tụt xuống `0.4105`) và độ lệch cỡ mẫu giữa các máy (`log_normal_quantity`, `coupled_qty_label`, `classwise_dirichlet`), trong khi `r_dup` cảnh báo hiện tượng lặp khung hình hoặc nhân bản mẫu ảo mà không lộ bất kỳ điểm ảnh nào.
- **Nhánh `1B` (Hình dạng phân phối nhãn bất biến hoán vị và ngưỡng bảo vệ ca hiếm $\tau = 5$):** Vector đếm lớp $s_k$ được giữ kín 100% bên trong bộ nhớ cục bộ của client và sắp xếp tăng dần trước khi tính `S_entropy`, `HD_uniform`, `m_missing_tau5`, `log_IR_capped` nhằm triệt tiêu cả sai số thứ tự cộng dấu phẩy động. Ngưỡng an toàn $\tau = 5$ trong `m_missing_tau5` ($\mathbb{I}[n_{k,c} < 5]$) và `log_IR_capped` (chỉ chia tỷ số giữa các lớp có $n_{k,c} \ge 5$, cắt trần logarit ở `6.0`) che giấu trọn vẹn `100.0%` (`1,424 / 1,424`) ô hiện diện hiếm $n_{k,c} \in \{1, 2, 3, 4\}$ trên tập 550 mẫu: kẻ tấn công quan sát đầu ra không thể phân biệt một lớp có `0` mẫu với một lớp có `1..4` ca bệnh hiếm, đồng thời tránh hiện tượng mẫu số $n_{k,c} = 1$ làm tỷ số mất cân bằng `IR` nổ nhạy cảm DP. Cặp `(m_missing_tau5, log_IR_capped)` tách bạch hoàn toàn hai cơ chế lệch nhãn có cùng mức Entropy thấp: `pathological_k2` khuyết cứng 8 lớp nhưng 2 lớp hiện diện cân bằng (`m_missing_tau5 = 0.80`, `log_IR_capped ~ 0.0`) so với `inner_dirichlet` hoặc `dirichlet_sinkhorn` có nhiều lớp hiện diện nhưng phân bố đuôi dài (`m_missing_tau5` thấp `0.19..0.32`, `log_IR_capped` cao).
- **Nhánh `1C` (Đặc trưng miền đầu vào $P_k(X)$ không nhãn):** Đo trực tiếp các biến dạng vật lý của dữ liệu ảnh trên miền `[0, 1]`. Ba chỉ số điểm ảnh `mu_luminance`, `sigma_contrast` và tỷ lệ chạm biên bão hòa `r_clip_sat` ($\mathbb{I}[x \le 0.01 \lor x \ge 0.99]$, $F_{\text{4-img}} = 4587.29$) bắt nhạy hiện tượng dịch sáng, đổi tương phản và cắt ngưỡng trong `brightness_contrast_shift`. Tỷ số năng lượng vi phân bậc nhất `r_hf_noise` đạt **$F_{\text{4-img}} = 47,290.87$** ($\text{SNR} = 606.52$), đo chính xác cường độ nhiễu hạt cảm biến trong `gaussian_noise_graded`. Độ đa dạng phổ trị riêng chuẩn hóa `vendi_diversity` trên ma trận Gram $20 \times 20$ phát hiện các silo bị gom vào một cụm kiểu hình hẹp như `fds_embedding` (cực tiểu client giảm từ `0.6404` trên `balanced_iid` xuống `0.4656`, đồng thời khoảng cách miền `feat_mmd_peer` tăng vọt **`15.8` lần** từ `0.0192` lên `0.3035`).
- **Nhánh `1D` (Độ nhất quán nhãn và đặc trưng $P_k(X, Y)$ tại $t = 0$):** Chỉ số `r_knn_disagree` lấy tối đa $n_s = 1,000$ mẫu đại diện tất định (`np.linspace`), chuẩn hóa z-score trên vector mô tả 20 chiều rồi tìm $k = 5$ láng giềng gần nhất theo độ tương đồng cosine để đo tỷ lệ bất đồng nhãn $\mathbb{I}[y_j \ne y_i]$. Vì phép so sánh chỉ kiểm tra hai mẫu gần nhau có cùng nhãn hay khác nhãn, kết quả bất biến 100% với mọi phép đổi tên lớp. Khi 30% nhãn bị lật ngẫu nhiên (`heterogeneous_label_noise`), các điểm ảnh nằm sát nhau trong cùng một cụm thị giác bị gán nhãn mâu thuẫn làm `r_knn_disagree` trên các máy nhiễu của `balanced_iid` bật từ `0.7543` lên `0.8377`, đạt **`ROC-AUC = 1.0000`** khi phát hiện máy nhiễu nhãn ngay tại $t = 0$ mà chưa cần bất kỳ mô hình học sâu nào.

### 3.3. Hai nâng cấp kỹ thuật trọng tâm phá vỡ điểm mù trên lưới 55 tổ hợp

Quá trình kiểm chứng thực nghiệm trên lưới 55 tổ hợp đã phát hiện và xử lý dứt điểm hai điểm mù cấu trúc của bộ phác thảo sơ bộ ban đầu:

#### Nâng cấp 1 (Nhánh `1C`): Phá điểm mù xoay ảnh `90° vs 270°` bằng `edge_anisotropy` và phác thảo `2x2`-Quadrant 20-D `DP-RFF`
- **Nguyên nhân điểm mù cũ:** Phiên bản mã mẫu ban đầu chỉ rút trích vector 12 chiều gồm trung bình màu toàn ảnh, độ lệch chuẩn toàn ảnh, nửa trên (`f_top`) và nửa dưới (`f_bot`). Khi ảnh gốc xoay `90°` hoặc xoay `270°`, nội dung trái và phải của ảnh gốc chuyển thành trên và dưới theo hai chiều ngược nhau, còn các thống kê toàn cục (`mu_luminance`, `sigma_contrast`, `r_hf_noise`) giữ nguyên bất biến (`diff = 0.0`), gây nhầm lẫn giữa các cụm xoay góc trong `rotation_clusters`.
- **Cơ chế khắc phục:**
  1. Bổ sung chỉ số bất đẳng hướng gradient cạnh `edge_anisotropy`:
     $$A_{\text{edge}, k} = \frac{\mathbb{E}[dx^2] - \mathbb{E}[dy^2]}{\mathbb{E}[dx^2] + \mathbb{E}[dy^2] + 10^{-8}} \in [-1, 1]$$
     Ảnh tự nhiên trong CIFAR-10 có phân bố năng lượng cạnh ngang và cạnh dọc không bằng nhau. Khi xoay ảnh `90°` hoặc `270°`, trục ngang $dx$ và trục dọc $dy$ đổi chỗ cho nhau làm $A_{\text{edge}, k}$ **đảo dấu tức thì**. Thực nghiệm trên toàn bộ 110 mẫu `rotation_clusters` ghi nhận giá trị trung bình của `edge_anisotropy` tại góc `0°` là **`-0.07114`**, góc `180°` là **`-0.07706`**, trong khi góc `90°` đảo sang **`+0.07031`** và góc `270°` đảo sang **`+0.07515`**.
  2. Mở rộng bộ mô tả mỗi bức ảnh lên **20 chiều bất đối xứng góc phần tư** gồm trung bình RGB của `2x2` góc phần tư (`TL`, `TR`, `BL`, `BR`: $4 \times 3 = 12$ chiều), vùng tâm `16x16` (`CTR`: 3 chiều), độ lệch chuẩn RGB toàn ảnh (`STD`: 3 chiều) và căn bậc hai năng lượng vi phân theo hai trục (`RMS_dx`, `RMS_dy`: 2 chiều). Vector 20 chiều này được chuẩn hóa bằng hằng số công khai cố định rồi chiếu qua ma trận tần số công khai $\Omega \in \mathbb{R}^{20 \times 16}$ ($\sigma = 0.60$) để tạo phác thảo hạt nhân `DP-RFF` chuẩn đơn vị:
     $$\psi_k = \frac{1}{n_k \sqrt{m}} \sum_{i=1}^{n_k} \begin{bmatrix} \cos(\Omega^T \phi(x_i)) \\ \sin(\Omega^T \phi(x_i)) \end{bmatrix} \in \mathbb{R}^{32}, \quad \|\psi_k\|_2 \le 1, \quad \Delta_2(\psi_k) = \frac{2}{n_k}$$
     Vì $\cos^2 + \sin^2 = 1$, mỗi mẫu đóng góp một vector có chuẩn $L_2$ bằng đúng `1`, mang lại cận độ nhạy Gaussian DP chính xác tuyệt đối $\Delta_2(\psi_k) = 2/n_k$ (Balog et al., ICML 2018) trong dung lượng chỉ `64 Bytes` ở định dạng `float16`.
- **Kết quả kiểm chứng:** Trên `balanced_iid__rotation_clusters`, khoảng cách RFF $\|\psi_{90} - \psi_{270}\|_2$ đạt **`0.1211`** (cao gấp **`6.28` lần** khoảng cách nền giữa hai client cùng góc xoay `0.0193`), và $\|\psi_0 - \psi_{180}\|_2$ đạt **`0.1760`** (ma trận khoảng cách đôi giữa 4 góc `0°, 90°, 180°, 270°` đều nằm trong khoảng `0.1211..0.1961`). Nhờ đó, bộ phân loại 4 góc xoay ở cấp client đạt độ chính xác tuyệt đối **`100.00%`**.

#### Nâng cấp 2 (Nhánh `1B`): Phá điểm mù liên máy giữa `majority_skew`, `rare_class_isolated` và `pathological_k2` bằng phác thảo trực giao Haar `label_peer_align`
- **Nguyên nhân điểm mù cũ:** Nếu từng client chỉ gửi các vô hướng nội bộ (`S_entropy`, `HD_uniform`, `m_missing_tau5`, `log_IR_capped`), một client chỉ nắm 2 lớp trong `pathological_k2` (nơi 10 máy chia đều xoay vòng các cặp lớp $(0,1), (1,2), \dots, (9,0)$) có hình dạng histogram cục bộ giống hệt một client nắm 2 lớp đa số trong `majority_skew` (nơi 70% số máy cùng dồn vào đúng 1 cặp lớp $(c_0, c_1)$). Muốn biết các máy đang **đụng độ trên cùng một cặp lớp** hay **bù trừ đều cho nhau**, hệ thống cần đo góc lệch giữa các vector nhãn mà tuyệt đối không được gửi $q_k$ trần lên server.
- **Cơ chế khắc phục:** Các client chia sẻ một hạt giống bí mật riêng (`client_sketch_seed`, server không được biết) để cùng sinh ma trận trực giao ngẫu nhiên phân phối đều Haar $Q \in O(C)$ qua phân rã QR có hiệu chỉnh dấu đường chéo (Mezzadri, 2007). Mỗi client nhân ma trận $Q$ với vector độ lệch nhãn so với mốc đều $u = \frac{1}{C}\mathbf{1}_C$:
  $$\tilde{q}_k = Q(q_k - u) \in \mathbb{R}^{C}, \quad \Delta_2(\tilde{q}_k) = \frac{\sqrt{2}}{n_k}$$
  Server chỉ nhận các phác thảo đã xoay $\tilde{q}_k$ (hoặc chỉ nhận ma trận tích vô hướng đôi) và tính độ tương đồng góc trung bình của từng máy với $K - 1$ máy còn lại:
  $$\bar{\rho}_{Y, k} = \frac{1}{K - 1} \sum_{j \ne k} \cos(\tilde{q}_k, \tilde{q}_j) = \frac{1}{K - 1} \sum_{j \ne k} \frac{\langle q_k - u, q_j - u \rangle}{\|q_k - u\|_2 \|q_j - u\|_2} \in [-1, 1]$$
  (quy ước bằng `0.0` khi $\|q_k - u\|_2 < 10^{-6}$). Do phép biến đổi trực giao bảo toàn tích vô hướng ($Q^T Q = I_C$), góc giữa mọi cặp client được giữ nguyên chính xác 100%. Đồng thời, vì $Q$ phân phối đều Haar trên nhóm trực giao $O(C)$ và bí mật với server, phân phối biên của $\{\tilde{q}_1, \dots, \tilde{q}_K\}$ trong mắt server bất biến với mọi phép hoán vị tên lớp $P \in O(C)$ (do $Q P^T$ có cùng phân phối Haar với $Q$), nên lượng thông tin tương hỗ mà server thu được về định danh lớp nào đang thiếu hay thừa bằng **`0`**.
- **Kết quả kiểm chứng:** Trên 550 mẫu, `label_peer_align` đạt chỉ số thống kê ANOVA cao nhất trong toàn bộ 15 tín hiệu đối với 11 cách chia dữ liệu (**$F_{\text{11-part}} = 4,632.74$** trên trung bình client và **$3,218.59$** trên độ lệch chuẩn client), đưa độ chính xác phân tách bộ ba `majority_skew` / `pathological_k2` / `rare_class_isolated` lên **`100.00%`**:
  - Ở `pathological_k2`: các cặp 2 lớp xoay vòng đối xứng nên mọi client đều có `label_peer_align` đồng nhất quanh **`-0.1111 ± 0.0007`** (`min = -0.1123`, `max = -0.1099`).
  - Ở `majority_skew`: 70% client cùng dồn vào 2 lớp đầu có tương đồng dương cao (**`max = +0.3334`**), trong khi 30% client giữ phần còn lại mang tương đồng đối lập (**`min = -0.5554`**, độ lệch chuẩn nội mẫu `0.4072`).
  - Ở `rare_class_isolated`: 20% client độc quyền 2 lớp hiếm bị tách biệt âm sâu (**`min = -0.6044`**), còn 80% client cùng chia đều 8 lớp phổ biến co cụm dương chặt (**`max = +0.6288`**, trung bình toàn mẫu **`+0.3819`**).

---

## 4. Kết quả Validation thực nghiệm trên toàn bộ 550 mẫu và Tương quan dự đoán 12 thuật toán

### 4.1. Test 1: Kiểm chứng bất biến hoán vị tên lớp và chống rò rỉ ca hiếm

| Hạng mục kiểm chứng bảo mật (`signal_validation_550.json`) | Bộ tín hiệu mới `data_signals` (`[15 x 10]`, $t=0$) | Bảng đếm cũ `s_k` & `Y3` (`FedLA`) |
| :--- | :--- | :--- |
| Số phép thử hoán vị tên lớp ngẫu nhiên (`55` tổ hợp $\times$ `5` hoán vị `y -> perm[y]`) | `275` phép thử | `275` phép thử |
| Sai số tuyệt đối lớn nhất trên dữ liệu xuất 6 chữ số thập phân | **`0.0`** (`100%` bằng không tuyệt đối) | Lộ `275 / 275` phép thử (`100.0%` thay đổi thứ tự/giá trị) |
| Sai số tuyệt đối lớn nhất trên `float64` thô chưa làm tròn | **`3.33e-16`** (`0.0` tuyệt đối ở `14/15` tín hiệu; eps máy ở `label_peer_align`) | Lộ toàn bộ định danh lớp |
| Sai khác giữa đường chạy GPU Full-Batch và CPU Chunked | **`0.0`** | Không áp dụng |
| Số ô ca hiếm đơn lẻ ($n_{k,c} = 1$) bị phơi bày trên 550 mẫu (`55,000` ô) | **`0` ô** (được che bởi ngưỡng $\tau = 5$) | **`587` ô** bị lộ trực tiếp lên server |
| Số ô hiện diện hiếm ($1 \le n_{k,c} \le 4$) bị phơi bày trên 550 mẫu | **`0 / 1,424` ô** (tỷ lệ bảo vệ **`100.0%`**) | **`1,424` ô** bị lộ trên `243 / 550` mẫu (`44.2%`) |

### 4.2. Test 2 & Test 3: Khả năng nhận diện Non-IID trên 550 mẫu (`data_signals` so với `Y_t123` cũ)

Đánh giá bằng kiểm định chéo **Leave-One-Seed-Out 10-Fold** (huấn luyện bộ dò trên 9 seed, kiểm tra trên 1 seed hoàn toàn độc lập, lặp qua cả 10 seed trên toàn bộ 550 mẫu; kèm kết quả bộ phân loại tuyến tính `Logistic-L2` để kiểm chứng tính tách tuyến tính):

| Bài toán nhận diện cấu trúc dữ liệu Non-IID | `data_signals` mới (`15` tín hiệu, $t=0$, riêng tư) | `Y_t123` cũ (`6` tín hiệu Vòng 1, cần SGD + lộ $s_k$) | `Y_safe_t0` cũ (chỉ giữ `Y1, Y2` an toàn ở $t=0$) |
| :--- | :---: | :---: | :---: |
| **11 cách chia dữ liệu (`partitioners`, 550 mẫu)** | **`99.64%`** (`F1 = 0.9964`; Linear `97.27%`) | `97.27%` (`F1 = 0.9727`; Linear `94.55%`) | `83.45%` (`F1 = 0.8181`; `classwise_dirichlet F1 = 0.0909`) |
| **4 phép biến đổi miền ảnh (`440` mẫu không nhiễu nhãn)** | **`100.00%`** (`F1 = 1.0000`; Linear `98.86%`) | `32.73%` (`F1 = 0.2898`; Linear `35.23%`) | **`25.00%`** (`F1 = 0.1000`, bằng đoán ngẫu nhiên `1/4`) |
| **5 phép biến đổi hậu phân hoạch (`transforms`, 550 mẫu)** | **`99.64%`** (`F1 = 0.9964`; Linear `98.00%`) | `44.18%` (`F1 = 0.4080`; Linear `46.55%`) | `31.45%` (`F1 = 0.1789`; 3 biến đổi ảnh có `F1 = 0.0`) |
| **Định danh đồng thời cả 55 tổ hợp (`550` mẫu, ngẫu nhiên `1.82%`)** | **`99.45%`** (`547 / 550` mẫu đúng; Linear `96.91%`) | `42.91%` (`F1 = 0.3848`; Linear `43.64%`) | `26.00%` (`F1 = 0.1534`; Linear `28.73%`) |
| **Tách bộ ba `majority_skew` / `pathological_k2` / `rare_class` (`150` mẫu)** | **`100.00%`** (cả ExtraTrees và Linear `100.00%`) | Cần lộ $s_k$ qua `Y3` | Không có thông tin tương quan liên máy |
| **Tách bộ ba họ Dirichlet (`inner` / `classwise` / `sinkhorn`, `150` mẫu)** | **`99.33%`** (`F1 = 0.9933`) | `89.33%` (`F1 = 0.8932`) | Rơi nặng ở `classwise` và `sinkhorn` (`F1 = 0.5593`) |
| **Phát hiện nhiễu lật nhãn `heterogeneous_label_noise` vs `identity` (`220` mẫu)** | **`99.09%`** cấp mẫu (**`ROC-AUC = 1.0000`** cấp client) | `87.90%` (`F1` lớp nhiễu nhãn) | `86.36%` cấp mẫu (bị đánh lừa trên `balanced_iid`) |

*(Kiểm tra cắt gọn tín hiệu thứ 16 `fisher_log_ratio`: khi thêm `fisher_log_ratio`, độ chính xác nhận diện 55 tổ hợp giữ nguyên ở `99.45%` và hệ số $R^2$ dự đoán 12 thuật toán chỉ nhích nhẹ từ `0.8268` lên `0.8288`, xác nhận danh mục 15 tín hiệu hiện tại đã gọn và đầy đủ thông tin).*

### 4.3. Dự đoán vector độ chính xác `accuracy_mean` 12 chiều và giảm Regret chọn thuật toán

Mục tiêu cuối cùng của bộ tín hiệu là dự đoán vector hiệu năng hội tụ `accuracy_mean = [A_1, ..., A_12]` của cả 12 thuật toán để chọn ra thuật toán tốt nhất cho từng bài toán Non-IID ngay trước Vòng 1. Trên tập 550 mẫu, mức trần lý tưởng **Oracle (chọn đúng đỉnh trong 12 thuật toán cho từng mẫu)** đạt **`59.95%`**, chọn ngẫu nhiên đồng đều 12 thuật toán đạt **`50.14%`** (`mean regret = 9.82%`), và thuật toán đơn lẻ cố định mạnh nhất toàn cục **`#5 FedA2W`** đạt **`55.50%`** (`mean regret = 4.45%`).

| Bộ đặc trưng đầu vào & Chế độ kiểm định chéo | Hệ số xác định $R^2$ (12 thuật toán, ExtraTrees / RidgeCV) | Tương quan hạng Spearman $\rho$ | Độ chính xác thuật toán được chọn (`Selected Acc`) | `Mean Regret` so với Oracle (`thấp hơn là tốt hơn`) | `Median Regret` trên 550 mẫu | Tỷ lệ trúng `Top-3` thuật toán thật | Tỷ lệ nằm trong `1.0%` quanh Oracle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chế độ 1: Leave-One-Seed-Out 10-Fold (550 mẫu)** | | | | | | | |
| **`data_signals` mới (`15` tín hiệu, $t=0$, riêng tư)** | **`0.8268`** / **`0.7566`** | **`0.5986`** | **`56.52%`** | **`3.43%`** *(giảm `22.9%` so với cố định)* | **`0.85%`** | **`58.00%`** | **`54.36%`** |
| `Y_t123` cũ (`6` tín hiệu Vòng 1, cần SGD + lộ $s_k$) | `0.6719` / `0.6391` | `0.5807` | `56.12%` | `3.83%` | `0.93%` | `54.91%` | `51.27%` |
| `Y_safe_t0` cũ (chỉ `Y1, Y2` tại $t=0$) | `0.6344` / `0.5594` | `0.5589` | `56.15%` | `3.80%` | `1.00%` | `52.55%` | `50.00%` |
| **Chế độ 2: Unseen-Combo 5-Fold GroupKFold (khái quát sang tổ hợp mới)** | | | | | | | |
| **`data_signals` mới (`15` tín hiệu, $t=0$, riêng tư)** | `0.6339` / **`0.7266`** | **`0.5787`** | **`56.19%`** | **`3.76%`** | **`0.96%`** | **`52.91%`** | **`50.73%`** |
| `Y_t123` cũ (`6` tín hiệu Vòng 1, cần SGD + lộ $s_k$) | `0.4733` / `0.5890` | `0.5421` | `56.11%` | `3.84%` | `1.04%` | `51.27%` | `49.27%` |
| `Y_safe_t0` cũ (chỉ `Y1, Y2` tại $t=0$) | `0.5092` / `0.4889` | `0.5322` | `55.74%` | `4.22%` | `1.12%` | `49.27%` | `48.00%` |

**Nhận xét từ số liệu dự đoán:**
- Ngay tại $t = 0$ mà chưa chạy một bước huấn luyện mạng nơ-ron nào, `data_signals` giải thích được **`82.68%` phương sai độ chính xác hội tụ của cả 12 thuật toán** ($R^2 = 0.8268$, đạt $R^2 > 0.80$ trên 10/12 thuật toán, cao nhất ở `FedCW: 0.8836`, `FedImp: 0.8758`, `FedA2W: 0.8757`, `FedAAW: 0.8577`, `FedLA: 0.8553`, `FedAWA: 0.8419`, `RegSimAgg: 0.8330`, `FedGBE: 0.8299`, `FedDisco: 0.8140`, `ShapFed-WA: 0.8059`), vượt ma trận Vòng 1 `Y_t123` tới **`+15.49` điểm phần trăm $R^2$**.
- Khi kiểm tra khái quát hóa nghiêm ngặt sang các tổ hợp `(partition, transform)` chưa từng xuất hiện trong tập huấn luyện (`Unseen-Combo 5-Fold GroupKFold`), mô hình hồi quy tuyến tính `RidgeCV` trên `data_signals` vẫn giữ được **`R^2 = 0.7266`**, cao hơn `+13.76` điểm phần trăm so với `Y_t123` (`0.5890`) và `+23.77` điểm phần trăm so với `Y_safe_t0` (`0.4889`). Điều này cho thấy 15 tín hiệu vật lý và hình học phân phối mang lại bề mặt ánh xạ trơn cho LLM suy luận trên các kịch bản Non-IID mới.

---

## 5. Thống kê 12 thuật toán (`T1..T6`) và cấu trúc tập dữ liệu hợp nhất `data_signal_and_accuracy_labels.jsonl`

### 5.1. Bảng hiệu năng hội tụ của cả 12 thuật toán trên 550 mẫu

| ID | Thuật toán | Nhóm cơ chế | Nhánh vận hành | `Mean Acc` trung bình (`± Std`) | Thắng `Top-1` (`550` mẫu) | Lọt `Top-3` (`550` mẫu) | Hạng TB (`1..12`) | `Avg Regret` tới Oracle | Vòng đạt đỉnh / dừng sớm TB |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `FedDisco` | `T1` Phân phối nhãn | Client signal ($d_k$) | `53.03% ± 16.64%` | `61` (`11.09%`) | `169` (`30.73%`) | `5.809` | `6.92%` | `17.66` / `21.32` |
| `2` | `FedImp` | `T1` Phân phối nhãn | Client signal ($S_k$) | `54.46% ± 16.50%` | `48` (`8.73%`) | `183` (`33.27%`) | `5.362` | `5.50%` | `17.67` / `21.42` |
| `3` | `FedLA` | `T1` Phân phối nhãn | Client signal ($W_k$) | `54.38% ± 16.48%` | `46` (`8.36%`) | `153` (`27.82%`) | `5.433` | `5.57%` | `17.47` / `21.15` |
| `4` | `FedGBE` | `T2` Hàm mất mát | Client signal ($\eta_k$) | `52.37% ± 18.56%` | `37` (`6.73%`) | `129` (`23.45%`) | `6.282` | `7.59%` | `18.75` / `22.07` |
| `5` | **`FedA2W`** | `T2` Hàm mất mát | Client signal ($l_k$) | **`55.50% ± 16.40%`** | `57` (`10.36%`) | `188` (`34.18%`) | **`5.029`** | **`4.45%`** | `19.74` / `23.03` |
| `6` | `FedAAW` | `T3` Chuẩn gradient | Client signal ($\|\nabla F_k\|_2^2$) | `54.99% ± 16.97%` | `82` (`14.91%`) | **`197` (`35.82%`)** | `5.075` | `4.96%` | `18.84` / `22.22` |
| `7` | `FedAWARE` | `T4` Căn chỉnh cập nhật | Hình học tại Server | `31.09% ± 17.99%` | `9` (`1.64%`) | `32` (`5.82%`) | `10.031` | `28.86%` | `10.27` / `14.65` |
| `8` | `FedAWA` | `T4` Căn chỉnh cập nhật | Hình học tại Server | `55.20% ± 16.31%` | `46` (`8.36%`) | `177` (`32.18%`) | `5.078` | `4.76%` | `18.01` / `21.63` |
| `9` | `FedMGDA+` | `T4` Căn chỉnh cập nhật | Hình học tại Server | `35.51% ± 20.13%` | `6` (`1.09%`) | `21` (`3.82%`) | `10.476` | `24.44%` | `13.56` / `17.64` |
| `10` | **`RegSimAgg`** | `T5` Đám mây tham số | Hình học tại Server | `50.78% ± 19.72%` | **`90` (`16.36%`)** | `164` (`29.82%`) | `6.275` | `9.17%` | `16.14` / `20.20` |
| `11` | `FedCW` | `T5` Đám mây tham số | Hình học tại Server | `50.08% ± 18.10%` | `10` (`1.82%`) | `44` (`8.00%`) | `7.876` | `9.87%` | `13.53` / `18.09` |
| `12` | `ShapFed-WA` | `T6` Hình học lớp cuối | Hình học tại Server | `54.23% ± 16.79%` | `58` (`10.55%`) | `193` (`35.09%`) | `5.275` | `5.73%` | `19.16` / `22.62` |

### 5.2. Phân hóa thuật toán dẫn đầu theo từng biến đổi và cách chia dữ liệu

- **Theo 5 phép biến đổi (`110` mẫu mỗi biến đổi):**
  - `identity` (Oracle `66.99%`): `FedA2W` đạt trung bình cao nhất (`62.97%`, sát sau là `FedAAW` `62.89%`, `FedImp` `62.86%`); `ShapFed-WA` và `FedDisco` đồng dẫn đầu số lần thắng Top-1 (`16` lần mỗi thuật toán).
  - `gaussian_noise_graded` (Oracle `59.37%`): `FedA2W` đạt trung bình cao nhất (`55.73%`, kế tiếp `FedAWA` `55.46%`, `FedAAW` `55.45%`); `FedAAW` thắng Top-1 nhiều nhất (`22` lần).
  - `rotation_clusters` (Oracle `51.01%`): `FedA2W` đạt trung bình cao nhất (`44.97%`, kế tiếp `FedAAW` `44.30%`, `FedAWA` `43.77%`); `RegSimAgg` thắng Top-1 nhiều nhất (`29` lần).
  - `brightness_contrast_shift` (Oracle `66.64%`): `FedAWA` (nhóm `T4`) dẫn đầu độ chính xác trung bình (`62.92%`, vượt `FedLA` `62.60%` và `FedA2W` `62.25%`); `FedDisco` thắng Top-1 nhiều nhất (`19` lần).
  - `heterogeneous_label_noise` (Oracle `55.77%`): `FedA2W` dẫn đầu trung bình (`51.59%`, kế tiếp `FedAWA` `51.26%`, `FedAAW` `50.84%`); `RegSimAgg` thắng Top-1 nhiều nhất (`32` lần, theo sau là `FedGBE` `19` lần và `FedA2W` `17` lần nhờ cơ chế phạt/lọc các máy có hàm mất mát hoặc tham số lệch bất thường do nhãn bẩn).
- **Theo 11 cách chia dữ liệu (`50` mẫu mỗi cách chia):**
  - `RegSimAgg` (`#10`) thống trị cả về trung bình lẫn số lần thắng Top-1 trên 3 phân hoạch không lệch nhãn cực đoan: `balanced_iid` (`67.15%`, `27/50` trận thắng), `log_normal_quantity` (`69.19%`, `18/50` trận thắng) và `fds_embedding` (`68.46%`, `16/50` trận thắng).
  - `FedAAW` (`#6`) dẫn đầu cả trung bình lẫn số lần thắng Top-1 trên `majority_skew` (`71.24%`, `19/50` trận thắng) và `coupled_qty_label` (`42.89%`, `18/50` trận thắng).
  - `FedA2W` (`#5`) dẫn đầu trung bình trên ba họ Dirichlet: `inner_dirichlet` (`52.55%`, nơi `ShapFed-WA` thắng Top-1 nhiều nhất với `11` lần), `classwise_dirichlet` (`60.15%`, thắng `11` lần) và `dirichlet_sinkhorn` (`57.84%`, nơi `ShapFed-WA` thắng Top-1 nhiều nhất với `11` lần).
  - `FedImp` (`#2`) đạt trung bình cao nhất trên `rare_class_isolated` (`57.43%`), trong khi `FedDisco` (`#1`) thắng Top-1 nhiều nhất (`23/50` lần).
  - `FedAWA` (`#8`) đạt trung bình cao nhất trên `left_tail_overfit` (`52.75%`, nơi `FedLA` thắng Top-1 `9` lần, `FedDisco` và `FedAWA` mỗi thuật toán thắng `7` lần).
  - `FedAWARE` (`#7`) đạt độ chính xác trung bình cao nhất trên phân hoạch khuyết lớp khắc nghiệt nhất `pathological_k2` (`25.96%`, vượt `FedAWA` `23.33%` và `FedDisco` `22.14%`), dù trung bình toàn cục thấp khi gặp lệch cỡ mẫu nặng (`log_normal_quantity` `19.91%`, `rare_class_isolated` `11.19%`). Sự phân hóa đối lập này giải thích vì sao LLM cần nhìn đồng thời `log_n_eff`, `m_missing_tau5`, `log_IR_capped` và `label_peer_align` để kích hoạt đúng thuật toán theo từng vùng dữ liệu.

### 5.3. Cấu trúc chuẩn của tệp dữ liệu hợp nhất `results/data_signal_and_accuracy_labels.jsonl`

Tệp `results/data_signal_and_accuracy_labels.jsonl` gồm đúng **`550 / 550` bản ghi** sắp theo `combo_id` (`0..54`) rồi đến `seed` (`42..909`). Toàn bộ `A_1..A_6` (`T1..T3`) được lấy từ nguồn chuẩn `results/raw_runs/t123_sessions/session_1..5.jsonl` (`550` dòng hoàn chỉnh, trong đó `544` dòng khớp sai số `0.0` với `results/raw_runs/all12_550.jsonl` và `6` dòng `left_tail_overfit__heterogeneous_label_noise__seed404..909` được cập nhật từ bản chạy chính thức của `session_5.jsonl`); toàn bộ `A_7..A_12` (`T4..T6`) được lấy từ `results/raw_runs/all12_550.jsonl` (`550` dòng hoàn chỉnh). Kiểm tra toàn vẹn xác nhận: `nan_or_inf_count = 0`, `client_label_counts_present_count = 0`, `legacy_Y_t123_present_count = 0`.

Mỗi dòng JSONL gồm 22 trường sạch:
- **Định danh mẫu (8 trường):** `sample_key` (`"{partition_name}__{transform_name}__seed{seed}"`), `combo_id` (`0..54`), `session_id` (`1..5`), `partition_name`, `transform_name`, `seed`, `num_clients` (`10`), `model_name` (`"resnet20"`).
- **Đầu vào tín hiệu riêng tư tại $t = 0$ (3 trường):**
  - `signal_names`: danh sách 15 tên tín hiệu theo đúng thứ tự của `CLIENT_SIGNAL_SPECS`.
  - `data_signals`: ma trận số thực `[15 x 10]` làm tròn 6 chữ số thập phân.
  - `data_signals_summary`: từ điển `{signal_name: {"mean", "std", "min", "max"}}` tóm tắt phân bố qua 10 client (làm tròn 4 chữ số thập phân, tối ưu độ dài token khi nhúng nhiều ví dụ vào prompt LLM).
- **Nhãn mục tiêu hiệu năng 12 thuật toán (11 trường):** `algo_index_map` (`"1": "FedDisco"` .. `"12": "ShapFed-WA"`), `accuracy_mean` (vector 12 số thực), `accuracy_per_client` (`[12 x 10]`), `best_algo_id` (`1..12`), `best_algo_name`, `top3_algo_ids`, `top3_algo_names`, `algo_ranking_desc` (xếp hạng `1..12` từ cao xuống thấp), `best_algo_per_client` (10 phần tử), `stopped_rounds` (12 phần tử), `best_rounds` (12 phần tử).

### 5.4. Gọi trích xuất tín hiệu trực tiếp trong Python

```python
from llm_selector.client_signals import (
    CLIENT_SIGNAL_SPECS,
    SIGNAL_NAMES,
    extract_client_signals_from_splits,
    extract_sample_client_signals,
)

# Trích xuất trực tiếp ở t = 0 cho một tổ hợp (không khởi tạo model, không lộ s_k)
record = extract_sample_client_signals(
    partition_name="majority_skew",
    transform_name="rotation_clusters",
    seed=42,
    num_partitions=10,
    device="cpu",  # Tự động khớp số học < 1e-6 (thực tế 0.0) với "cuda" trên Colab G4
)

print(record["signal_names"])               # 15 tên tín hiệu (1A, 1B, 1C, 1D)
print(len(record["data_signals"]), len(record["data_signals"][0]))  # 15 x 10
print(record["data_signals_summary"]["label_peer_align"])
print(record["data_signals_summary"]["edge_anisotropy"])
```

---

## 6. Nguồn tài liệu học thuật tham khảo

1. **Balog, M., Tolstikhin, I., & Schölkopf, B. (2018).** *Differentially Private Database Release via Kernel Mean Embeddings*. ICML 2018, PMLR 80 (`arXiv:1710.01641`). Cơ sở chứng minh cận độ nhạy chính xác $\Delta_2(\psi_k) = 2/n_k$ cho phác thảo trung bình hạt nhân RFF chuẩn đơn vị.
2. **Mezzadri, F. (2007).** *How to Generate Random Matrices from the Classical Compact Groups*. Notices of the AMS, 54(5):592-604 (`arXiv:math-ph/0609050`). Thuật toán phân rã QR hiệu chỉnh dấu sinh ma trận trực giao phân phối đều Haar $Q \in O(C)$ cho `label_peer_align`.
3. **Rahimi, A., & Recht, B. (2007).** *Random Features for Large-Scale Kernel Machines*. NeurIPS 2007. Định lý Bochner cho xấp xỉ khoảng cách MMD bằng Random Fourier Features.
4. **Friedman, D., & Dieng, A. B. (2023).** *The Vendi Score: A Diversity Evaluation Metric for Machine Learning*. Transactions on Machine Learning Research (`arXiv:2210.02410`). Độ đa dạng phổ trị riêng `vendi_diversity`.
5. **Jiménez-Gutiérrez, D. M., et al. (2024).** *FedArtML: A Tool to Facilitate the Generation of Non-IID Datasets in a Controlled Way to Support Federated Learning Research*. IEEE Access, 12:81004-81016 (`DOI: 10.1109/ACCESS.2024.3410026`). Chuẩn hóa khoảng cách Hellinger `HD_uniform` cho phân phối nhãn FL.
6. **Li, Q., Diao, Y., Chen, Q., & He, B. (2022).** *Federated Learning on Non-IID Data Silos: An Experimental Study (NIID-Bench)*. IEEE ICDE 2022 (`DOI: 10.1109/ICDE53745.2022.00077`).
7. **Ye, R., Xu, M., Wang, J., Xu, C., Chen, S., & Wang, Y. (2023).** *FedDisco: Federated Learning with Discrepancy-Aware Collaboration*. ICML 2023, PMLR 202 (`arXiv:2305.19229`).
8. **Tran, S. N., Ta, V.-C., & Tran, D. (2025).** *FedImp: Enhancing Federated Learning Convergence With Impurity-Based Weighting*. IEEE Transactions on Artificial Intelligence (`DOI: 10.1109/TAI.2025.3605307`).
9. **Chatalic, A., Schellekens, V., Houssiau, F., Yves-Alexandre, D. M., Jacques, L., & Gribonval, R. (2021).** *Compressive Learning with Privacy Guarantees*. Information and Inference: A Journal of the IMA (`DOI: 10.1093/imaiai/iaab005`).
