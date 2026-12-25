# Ghi chú thiết kế kịch bản kiểm thử LLM chọn thuật toán Học liên kết

Tài liệu này tổng hợp các nguyên nhân gây giật cục và sai lệch thực tế ở kịch bản kiểm thử hiện tại, định hướng thiết kế lại theo 2 kịch bản mới (Tĩnh tới hội tụ và Động theo giai đoạn có ngưỡng dịch chuyển), đồng thời quy ước rõ cách chọn hạt giống (`seed`), cách chia và phép biến đổi (quen hay lạ) để kiểm chứng thực chất khả năng thích ứng của LLM với dữ liệu mới.

## 1. Các vấn đề gây giật cục và vênh thực tế ở kịch bản hiện tại

### 1.1. Chế độ đổi dữ liệu sau mỗi 1 vòng cập nhật trọng số
Ở kịch bản động hiện tại trong notebook đánh giá, sau đúng 1 vòng cập nhật trọng số từ server xuống client, hệ thống lập tức bỏ bộ dữ liệu cũ và bốc ngẫu nhiên một cặp `(cách chia + biến đổi)` hoàn toàn khác cho vòng kế tiếp (15 vòng đổi tới 15 kiểu dữ liệu khác nhau):
- **Sốc hướng cập nhật liên tục:** Mạng mới cập nhật trọng số theo một miền dữ liệu (ví dụ ảnh sạch cân bằng) được 1 vòng thì vòng kế tiếp đã bị giật sang miền khác (xoay 90°/180°/270°, khuyết 8/10 lớp, hoặc lật 30% nhãn). Các lớp chuẩn hóa lô (`BatchNorm`) và tầng phân loại cuối bị kéo qua lại liên tục, khiến mô hình không kịp hội tụ trên bất kỳ phân phối nào.
- **Phá hỏng trạng thái tích lũy của các thuật toán có nhớ lịch sử:** Các thuật toán như `FedAWARE` (động lượng độ dời), `FedAAW` (tích lũy chuẩn gradient), `RegSimAgg` (lưu bộ tham số vòng trước), `FedCW` (khoảng cách vòng trước), `ShapFed-WA` (làm mượt EMA) và `MOON` (so sánh mô hình cục bộ vòng trước) đều giả định phân phối dữ liệu của các máy khách ổn định qua nhiều vòng liên tiếp. Đổi dữ liệu sau mỗi 1 vòng biến bộ nhớ lịch sử thành nhiễu.
- **Lệch pha với kho dữ liệu 550 mẫu:** Bảng điểm trong kho 550 mẫu đo độ chính xác khi chạy một mạch tới hội tụ (15 đến 30 vòng) trên cùng một bộ dữ liệu cố định, không phải điểm tăng thêm sau 1 vòng đơn lẻ.

### 1.2. Hiện tượng giật cục quyết định (`policy chattering`) khi gọi LLM liên tục
Nếu không có cổng chặn theo ngưỡng thay đổi tín hiệu mà gọi lại LLM ở mọi vòng:
- **Bất định xác suất phía máy chủ API:** Ngay cả khi đặt `temperature = 0` và gửi cùng một nội dung, các cụm máy chủ GPU suy luận LLM vẫn có sai lệch dấu phẩy động nhỏ do gom lô động. Khi hai thuật toán dẫn đầu có điểm sát nhau (ví dụ `FedA2W` và `FedAWA`), gọi lại cùng một tình huống vẫn có thể cho ra X ở vòng này và Y ở vòng sau nếu không dùng bộ nhớ đệm khóa cố định.
- **Trượt bộ nhớ đệm khi dữ liệu nhích nhẹ trong cùng một pha:** Trong thực tế, giữa hai vòng liên tiếp trong cùng một giai đoạn, các máy khách có thể có thêm vài mẫu mới hoặc chỉ một phần máy khách tham gia vòng đó. Bản chất dữ liệu chưa hề đổi pha nhưng 15 tín hiệu nhích nhẹ cỡ `0.002` đến `0.01`, làm trượt mã băm lưu sẵn, buộc gọi mạng lại, làm Top-60 láng giềng xê dịch 1 đến 2 mẫu và dễ khiến LLM đảo thuật toán liên tục.

### 1.3. Hai điểm yếu về độ trung thực của bài đánh giá hiện tại
- **Bản hướng dẫn gửi LLM đang có luật gợi ý gắn tên kịch bản:** Phần mô tả thuật toán trong prompt hiện đang ghi sẵn khá nhiều nhận xét gắn trực tiếp tên các cách chia và phép biến đổi của lưới 550 mẫu. Khi giấu 10 hạt giống của một tổ hợp để kiểm tra, các câu gợi ý bằng chữ này vẫn vô tình "mớm bài" cho LLM.
- **Bộ tìm Top-K hiện tại chưa nâng lên `L-NCA`:** Hàm lọc 60 mẫu gần nhất đang dùng Z-score L2 trên 60 chiều (chặn sàn `1e-6`), chưa chuyển sang phép chiếu `L-NCA` (`16` chiều) đã kiểm chứng trong [experimental_methodology_and_results.md](./experimental_methodology_and_results.md).

## 2. Định hướng thiết kế 2 kịch bản kiểm thử mới

Thay cho chế độ đổi dữ liệu sau mỗi 1 vòng, bài kiểm thử sống với LLM nên chốt lại thành đúng 2 kịch bản rõ ràng:

### 2.1. Kịch bản 1: Kiểm thử tĩnh tới hội tụ trên từng bộ dữ liệu độc lập
Mục đích: Đo chính xác khả năng chọn thuật toán của LLM từ đầu phiên trên một bài toán hoàn chỉnh, khớp 100% với bản chất của kho 550 mẫu.
- **Cách chạy:**
  1. Khởi tạo 1 bộ dữ liệu $A$ độc lập (có hạt giống, cách chia và phép biến đổi cố định suốt phiên) và cố định 1 bộ trọng số mạng ban đầu $w_0$.
  2. Tại thời điểm ban đầu $t = 0$ (trước khi huấn luyện), trích 15 tín hiệu riêng tư của bộ $A$, lọc Top-$K$ mẫu tương đồng từ kho tham chiếu (đã loại trừ các mẫu trùng kịch bản nếu cần) và gọi LLM **đúng 1 lần** để chọn 1 thuật toán $a^* \in \{1..12\}$.
  3. Chạy thuật toán $a^*$ **một mạch tới khi hội tụ** (ví dụ `20` đến `30` vòng, hoặc dừng sớm `patience = 5`) trên bộ $A$.
  4. Chạy đối chứng toàn bộ `14` thuật toán cố định còn lại (`FedAvg`, `MOON` và `11` thuật toán kia trong nhóm `T1..T6`) **tới khi hội tụ** trên đúng bộ $A$ và đúng $w_0$.
- **Cách chấm điểm:** Thuật toán đạt độ chính xác cao nhất trong 12 ứng viên `T1..T6` trên chính lượt chạy bộ $A$ đó là mốc Oracle thực tế (không cần mượn nhãn của hạt giống cũ). Tính độ chính xác của $a^*$, khoảng cách hối tiếc (`Regret = Oracle - LLM`), thứ hạng của $a^*$, và lặp lại trên nhiều bộ $A_1, A_2, \dots, A_m$ độc lập để lấy trung bình.

### 2.2. Kịch bản 2: Kiểm thử động theo giai đoạn dài kèm cổng phát hiện dịch chuyển (`Drift Gate`)
Mục đích: Mô phỏng đúng vận hành Học liên kết thực tế khi phân phối dữ liệu ổn định trong một thời gian rồi mới dịch chuyển sang trạng thái mới.
- **Cách chạy (ví dụ phiên `30` vòng chia làm `3` giai đoạn nối tiếp nhau, giữ nguyên trọng số mạng đang học dở):**
  - **Pha 1 (Vòng `1..10`):** Dữ liệu giữ nguyên ở bộ $A_1$ để mô hình học và hội tụ ổn định.
  - **Pha 2 (Vòng `11..20`):** Dữ liệu dịch chuyển sang bộ $A_2$ (khác cách chia và/hoặc phép biến đổi), giữ nguyên trọng số từ cuối Vòng 10 học tiếp.
  - **Pha 3 (Vòng `21..30`):** Dữ liệu dịch chuyển tiếp sang bộ $A_3$, giữ nguyên trọng số từ cuối Vòng 20 học tiếp.
- **Cơ chế cổng ngưỡng dịch chuyển (`Drift Gate`) + khóa hồi (`Cooldown`) chống giật cục:**
  1. Tại **Vòng 1**, luôn trích 15 tín hiệu, chiếu qua `L-NCA` thành vector neo $e_{\text{anchor}} \in \mathbb{R}^{16}$, gọi LLM **đúng 1 lần** để chọn thuật toán $a_1^*$.
  2. Tại đầu mỗi vòng $t \ge 2$, tính lại 15 tín hiệu và chiếu sang $e_t \in \mathbb{R}^{16}$ (mất chưa tới `0.1 ms`, không gọi API). Tính khoảng cách dịch chuyển $d_{\text{drift}} = \|e_t - e_{\text{anchor}}\|_1$ (hoặc chuẩn $L_2$).
  3. **Quy tắc kích hoạt:**
     - Nếu $d_{\text{drift}} \le \tau_{\text{drift}}$ (hoặc đang trong thời gian khóa hồi `cooldown = 3` vòng kể từ lần đổi gần nhất): **giữ nguyên thuật toán đang chạy**, không gọi LLM.
     - Nếu $d_{\text{drift}} > \tau_{\text{drift}}$ (phát hiện dữ liệu vừa đổi pha tại Vòng 11 và Vòng 21): **gọi LLM đúng 1 lần** để chọn thuật toán mới $a_{\text{new}}^*$, cập nhật $e_{\text{anchor}} \leftarrow e_t$, và **đặt lại bộ nhớ tích lũy cũ** của chiến lược (động lượng, lịch sử khoảng cách, EMA) để tránh nhiễu từ pha trước kéo lệch pha mới.
  4. **Cách đặt ngưỡng $\tau_{\text{drift}}$ không đoán mò:** Tính trên tập `Train` của kho 550 mẫu phân bố khoảng cách giữa hai hạt giống khác nhau của **cùng một kịch bản** (nhỏ) và phân bố khoảng cách giữa **hai kịch bản khác nhau** (lớn). Đặt $\tau_{\text{drift}}$ tại phân vị `99%` của khoảng cách nội kịch bản (hoặc điểm giữa hai phân bố).
- **Cách chấm điểm:** Cho `14` thuật toán cố định (`FedAvg`, `MOON` và `12` thuật toán `T1..T6`) chạy xuyên suốt cùng chuỗi `3` pha `30` vòng trên cùng trọng số khởi tạo $w_0$. So sánh độ chính xác cuối từng pha (Vòng 10, Vòng 20, Vòng 30), đường cong hội tụ theo vòng, và tổng số lần gọi API (chỉ `3` lần cho cả `30` vòng thay vì `30` lần).

## 3. Hai kịch bản mới có kiểm tra được khả năng thích ứng với dữ liệu mới (OOD) không?

**Có, nhưng chỉ khi thỏa mãn 3 điều kiện thiết kế đi kèm.** Nếu vẫn chạy trên các kịch bản quen trong lưới 55 tổ hợp và giữ nguyên câu gợi ý mớm bài trong prompt thì hai kịch bản trên mới chỉ kiểm tra được khả năng *ghi nhớ và chọn đúng trên tập quen*, chưa chứng minh được khả năng *thích ứng với dữ liệu mới ngoài đời*.

Để thực sự kiểm định khả năng thích ứng với dữ liệu mới (Out-of-Distribution), bắt buộc phải đi kèm 3 điều kiện:
1. **Làm sạch hướng dẫn gửi LLM:** Xóa toàn bộ các câu gợi ý gắn tên 11 cách chia và 5 phép biến đổi khỏi System Prompt; chỉ giữ định nghĩa vật lý của 15 tín hiệu và cơ chế toán học nguyên bản theo bài báo của 12 thuật toán.
2. **Dùng không gian truy hồi định hướng theo hiệu năng thuật toán và truyền thêm chỉ số độ lạ:**
   - Khi chạy với dữ liệu hoàn toàn lạ ngoài 55 tổ hợp, ưu tiên bản `L-NCA` huấn luyện hồi quy trực tiếp trên vector `accuracy_mean` 12 chiều (thay vì ép dữ liệu vào 55 cụm cứng), vì các tình huống khác nguồn gốc nhưng cùng làm một nhóm thuật toán thắng sẽ nằm gần nhau.
   - Truyền kèm khoảng cách `d_1..d_k` của Top-$K$ ví dụ vào ngữ cảnh gửi LLM để LLM tự biết mẫu hiện tại nằm sát kho kinh nghiệm hay đang nằm ngoài phân phối (OOD) và cần dựa nhiều hơn vào suy luận cơ chế.
3. **Thiết kế nguồn dữ liệu đầu vào cho cả Kịch bản 1 và Kịch bản 2 theo 3 tầng từ quen đến lạ hẳn** (quy ước chi tiết ở Mục 4 bên dưới).

## 4. Quy ước chi tiết về hạt giống (`seed`), cách chia và phép biến đổi

### 4.1. Nguyên tắc chọn hạt giống (`seed`)
- **Tuyệt đối không dùng lại 10 hạt giống gốc `[42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`** cho mọi lượt chạy sống của Kịch bản 1 và Kịch bản 2.
- Chốt một bộ **hạt giống kiểm định mới hoàn toàn** ngoài kho 550 mẫu, ví dụ `TEST_SEEDS = [2026, 3037, 4049]` (mỗi cấu hình chạy ít nhất 1 đến 3 seed mới để tránh ăn may theo một hạt giống đơn lẻ).
- *(Ngoại lệ duy nhất là bài đánh giá nhanh Offline trên kho 550 mẫu không huấn luyện lại: dùng dữ liệu sẵn trong kho nhưng nâng mức ẩn đề từ giấu 1 tổ hợp lên **giấu trọn 1 cách chia `50` mẫu** và **giấu trọn 1 phép biến đổi `110` mẫu**.)*

### 4.2. Ma trận chọn cách chia + phép biến đổi theo 3 tầng độ lạ

| Tầng kiểm định | Hạt giống (`seed`) | Cách chia và phép biến đổi | Kho tham chiếu cấp cho LLM | Khả năng được kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| **Tầng 1: Quen trong lưới (Ẩn đề nghiêm ngặt)** | **Mới** (`2026, 3037, 4049`) | Chọn `3` đến `5` cặp `(chia + biến đổi)` đại diện trong `55` tổ hợp (ví dụ: sạch cân bằng, Dirichlet + dịch sáng, lớp hiếm + nhiễu ảnh, nhiễu nhãn). | Kho `550` mẫu CIFAR-10 nhưng **giấu sạch toàn bộ mẫu cùng cách chia hoặc cùng tổ hợp** với bài đang thi. | Kiểm chứng độ nhất quán giữa bảng điểm kho 550 mẫu và chạy hội tụ sống trên hạt giống mới. |
| **Tầng 2: Lạ ngoài lưới trên CIFAR-10 (Pha trộn đa nhiễu)** | **Mới** (`2026, 3037, 4049`) | **Không dùng bất kỳ cặp đơn lẻ nào trong 55 tổ hợp cũ.** Tạo kịch bản pha trộn thực tế chưa từng gặp: ví dụ thay tham số lệch ($\alpha = 0.12$ hoặc $\alpha = 0.75$), ghép **đồng thời nhiều biến đổi** (nhiễu ảnh nhẹ + dịch tương phản + 15% nhiễu nhãn + cắt đuôi nhỏ ở 2 máy), và đổi số máy khách sang $K = 15$ hoặc $K = 20$ thay vì $K = 10$. | Toàn bộ `550` mẫu CIFAR-10 (vì kịch bản thi không thuộc tổ hợp nào trong `550` mẫu). | Kiểm chứng trực tiếp câu hỏi: *"Nếu dữ liệu thật không khớp cái nào trong 55 tổ hợp thì LLM có suy luận thích ứng được không?"* |
| **Tầng 3: Lạ hoàn toàn xuyên bộ dữ liệu (`CIFAR-100`, hoặc thêm `SVHN`/`CINIC-10`)** | **Mới** (`2026, 3037, 4049`) | Áp dụng cả Kịch bản 1 (tĩnh `25` vòng) lẫn Kịch bản 2 (`3` pha x `10` vòng = `30` vòng có `drift gate`) trên **CIFAR-100 (`100` lớp)** với các kịch bản lệch pha trộn. | Vẫn dùng nguyên kho `550` mẫu **CIFAR-10 (`10` lớp)** làm kinh nghiệm tham chiếu. | Kiểm chứng tổng quát hóa xuyên tập dữ liệu và xuyên số lượng lớp ($C = 10 \to C = 100$). |

### 4.3. Gợi ý 2 chuỗi pha mẫu cho Kịch bản 2 (`30` vòng, `3` pha x `10` vòng)
- **Chuỗi 2A (Trên CIFAR-10, hạt giống mới `2026`, pha trộn ngoài lưới):**
  - Vòng `1..10` (Pha 1): Dữ liệu tương đối cân bằng, ảnh sạch, cỡ mẫu hơi lệch nhẹ (nhóm hình học tham số như `RegSimAgg` thường chiếm ưu thế).
  - Vòng `11..20` (Pha 2): Dịch chuyển sang lệch nhãn gắt ($\alpha = 0.15$) ghép đồng thời dịch sáng/tương phản + nhiễu Gaussian nhẹ (cần chuyển sang nhóm cân bằng cập nhật hoặc gradient như `FedAWA` / `FedAAW`).
  - Vòng `21..30` (Pha 3): Xuất hiện `30%` máy bị lật `25%` nhãn cục bộ kèm `2` máy cỡ mẫu cực nhỏ (cần chuyển sang nhóm chống ngoại lai hàm mất mát như `FedA2W` / `FedGBE`).
- **Chuỗi 2B (Trên CIFAR-100 `100` lớp, hạt giống mới `2026`):** Giữ cấu trúc chuyển 3 pha tương tự Chuỗi 2A (ổn định 10 vòng/pha), dùng `drift gate` đo trên 15 tín hiệu đã chuẩn hóa theo $\ln(100)$ để kiểm tra xem hệ thống có tự phát hiện đúng mốc chuyển pha ở Vòng 11 và Vòng 21 trên bộ dữ liệu mới và chọn thuật toán thắng 14 đối thủ cố định hay không.
