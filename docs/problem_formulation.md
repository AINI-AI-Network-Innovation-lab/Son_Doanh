# Problem Formulation — Chọn Thuật Toán Động Chống Sốc Phân Phối trong Federated Learning

---

## 1. Bối cảnh & Điểm gãy thực tế

Trong Federated Learning có dữ liệu thay đổi theo thời gian, mỗi khi phân phối dữ liệu trên client đổi sang kiểu chia mới, mọi thuật toán tổng hợp đều chịu một cú sụt giảm độ chính xác.

Quan sát từ thực nghiệm sơ bộ cho thấy **2 điểm gãy đối xứng** của cổng phát hiện drift thuần dữ liệu:

1. **Bỏ sót cú sốc — False Negative:**
   - Khi chuyển từ một kiểu Non-IID nặng sang một kiểu Non-IID nặng khác, bộ 15 tín hiệu đo thuần trên dữ liệu có thống kê gộp gần giống nhau.
   - Kết quả là $d_t \le \tau$, hệ thống không gọi LLM đổi thuật toán, làm cận dưới accuracy tụt sâu hơn cả thuật toán tĩnh.
   - **Nguyên nhân:** Các tín hiệu cũ chỉ đo trên dữ liệu cục bộ, chưa đo phản ứng của mô hình toàn cục $w_{t-1}$ gửi xuống đầu vòng. Nếu chạy 1 lượt forward đầu vòng để đo `pre_update_loss`, cú sốc thật sẽ làm loss tăng vọt ngay lập tức.

2. **Báo động giả & nhảy thuật toán quá dày — False Positive:**
   - Khi chuyển từ Non-IID sang gần giống IID hoặc ngược lại, $d_t$ đều tăng rất lớn vì $d_t$ là khoảng cách vô hướng, không phân biệt dữ liệu vừa trở nên **khó hơn** hay **dễ hơn**.
   - Chiều **Non-IID → gần IID**: dữ liệu dễ đi, loss đi ngang hoặc giảm, mô hình không bị sốc, và đa số thuật toán tổng hợp tự suy biến về gần `FedAvg` → không cần gọi LLM, có thể chuyển thẳng về `FedAvg`.
   - Chiều **gần IID → Non-IID**: dữ liệu khó lên, loss tăng vọt → cú sốc thật cần gọi LLM chọn thuật toán.
   - Ngoài ra, đổi thuật toán liên tục còn phá vỡ bộ nhớ tích lũy như momentum hoặc EMA của các thuật toán stateful vốn cần 1–2 vòng để thích nghi.

---

## 2. Thực thể, Không gian dữ liệu & Ký hiệu

Xét hệ thống Federated Learning gồm $K$ client và 1 server huấn luyện mô hình toàn cục $w_t \in \mathbb{R}^d$ qua $T$ vòng giao tiếp:

- $\mathcal{D}^{(t)} = \{D_1^{(t)}, \dots, D_K^{(t)}\}$ : toàn bộ tập dữ liệu đã chia cho $K$ client tại vòng $t$, trong đó $D_k^{(t)}$ là gói dữ liệu của client $k$.
- $s_t$ : trạng thái phân phối ẩn tại vòng $t$, tương ứng với `data_seed` do một `SeedPolicy` điều khiển.
- $\mathcal{T}_{\text{drift}} = \{t \in \{2, \dots, T\} : s_t \neq s_{t-1}\}$ : tập các vòng xảy ra thay đổi phân phối dữ liệu.
- $\mathbf{z}_t = (\mathbf{z}_t^{\text{data}}, \mathbf{z}_t^{\text{model}}) \in \mathcal{Z}$ : vector tín hiệu tóm tắt gửi về server, gồm 15 tín hiệu dữ liệu cục bộ và tín hiệu thứ 16 là `pre_update_loss` của mô hình $w_{t-1}$ đầu vòng.
- $\mathcal{A} = \{a_1, a_2, \dots, a_M\}$ : tập hữu hạn gồm $M$ thuật toán tổng hợp ứng viên tại server.
- $d_t$ : độ lệch đặc trưng dữ liệu tại vòng $t$ so với vòng neo gần nhất.
- $\tau$ : nếu $d_t > \tau \Rightarrow$ dữ liệu bị lệch đi so với vòng neo.
- $\Delta L_t = \overline{L}_t - \overline{L}_{t-1}$ : độ tăng loss trung bình khi chạy forward mô hình $w_{t-1}$ ngay tại client ở đầu vòng $t$, đi kèm độ tăng độ lệch chuẩn $\Delta L_t^{\text{std}}$ và độ tăng giá trị cực đại $\Delta L_t^{\text{max}}$ ngang qua $K$ client.
- $\tau_L, \tau_L^{\text{std}}, \tau_L^{\text{max}}$ : bộ ngưỡng phát hiện cú sốc loss theo **quy tắc kết hợp lai**:
  $$\text{loss\_shock}_t \;\equiv\; \big(\Delta L_t > \tau_L\big) \;\lor\; \big(\Delta L_t^{\text{std}} > \tau_L^{\text{std}} \;\land\; \Delta L_t^{\text{max}} > \tau_L^{\text{max}}\big)$$
  - **Vì sao không dùng thuần VÀ cả 3:** sẽ bỏ sót 2 tình huống quan trọng — sốc toàn mạng đồng đều khiến `mean` vọt lên nhưng `std` gần như không tăng, và sốc cục bộ ở 2–3 client khiến `std` và `max` vọt lên nhưng `mean` toàn mạng tăng ít.
  - **Vì sao không dùng thuần HOẶC tách lẻ cả 3:** dễ gây báo động giả khi chỉ có 1 client nhiễu nhẹ làm `max` nhích lên.
  - **Ưu điểm của quy tắc lai:** nhánh 1 bắt gọn cú sốc toàn mạng ngay cả khi `std` đứng yên; nhánh 2 bắt gọn cú sốc cục bộ trên một nhóm nhỏ client đồng thời ghép VÀ giữa `std` và `max` để chống báo động giả do nhiễu lẻ.
  - **Thứ tự ưu tiên:** luôn kiểm tra $\text{loss\_shock}_t$ trước nhánh `approx-IID` để tránh bẫy nhiễu lật nhãn có phân phối nhãn nhìn cân bằng nhưng loss tăng vọt.

**Quy tắc ra quyết định của chính sách chọn động $\pi$ tại vòng $t$:**

$$a_t = \begin{cases} \pi_{\text{LLM}}(\mathbf{z}_t, \mathcal{H}_{t-1}) \in \mathcal{A}, & \text{nếu } g_t = 1 \text{ — phát hiện cú sốc thật} \\ \text{FedAvg}, & \text{nếu } g_t = 0 \text{ và dữ liệu chuyển về vùng gần IID} \\ a_{t-1}, & \text{nếu } g_t = 0 \text{ — giữ nguyên thuật toán hiện tại} \end{cases}$$

---

## 3. Ràng buộc thực tế

1. **Không biết trước thời điểm và kiểu đổi phân phối:** Server không biết khi nào $s_t$ đổi và đổi sang kiểu Non-IID nào, nên không tồn tại một thuật toán tĩnh tối ưu cho mọi vòng.
2. **Bảo toàn quyền riêng tư:** Server chỉ dùng vector tín hiệu tóm tắt $\mathbf{z}_t$, không truy cập ảnh thô hay nhãn từng mẫu của client.
3. **Chi phí tín hiệu nhẹ:** Tín hiệu sốc mô hình chỉ tốn 1 lượt forward không backward trên $w_{t-1}$ ngay đầu vòng, không thêm vòng giao tiếp và không chạy thử song song nhiều thuật toán.
4. **Giới hạn ngân sách gọi LLM & độ trễ:**
   - Tỷ lệ vòng gọi LLM không vượt quá ngân sách $B_{\text{call}}$ để tránh gọi ở mọi vòng:
     $$\frac{1}{T}\sum_{t=1}^{T} g_t \le B_{\text{call}}$$
   - Thời gian trích xuất tín hiệu và ra quyết định mỗi vòng không vượt quá độ trễ cho phép $L_{\max}$:
     $$\text{Latency}(\mathbf{z}_t, \pi) \le L_{\max}$$

---

## 4. Hàm mục tiêu

Ký hiệu:
- $\text{Acc}(\pi, t)$ : độ chính xác tại vòng $t$ khi chạy theo chính sách chọn động $\pi$.
- $\text{Acc}(a, t)$ : độ chính xác tại vòng $t$ khi chạy cố định một thuật toán tĩnh $a \in \mathcal{A}$ từ đầu đến cuối.
- $\Delta_t(\pi)$ : **độ tụt bất lợi** tại vòng $t$ so với thuật toán tĩnh tốt nhất ở vòng đó — bằng $0$ nếu $\pi$ thắng hoặc hòa, lớn hơn $0$ nếu $\pi$ thua:
  $$\Delta_t(\pi) \;=\; \max\Big(0,\; \max_{a \in \mathcal{A}} \text{Acc}(a, t) - \text{Acc}(\pi, t)\Big)$$
- $\text{WorstDrop}_{\alpha}(\pi)$ : **độ tụt trung bình ở $\alpha\%$ vòng thua nặng nhất** — ví dụ với $\alpha = 20\%$ trên 20 vòng thì lấy trung bình của 4 vòng có $\Delta_t(\pi)$ lớn nhất.

**Bài toán tối ưu hóa có ràng buộc:**

$$\min_{\pi} \;\; \underbrace{-\frac{1}{T}\sum_{t=1}^{T} \text{Acc}(\pi, t)}_{\text{(1) Tăng accuracy trung bình}} \;+\; \lambda_1 \underbrace{\text{WorstDrop}_{\alpha}(\pi)}_{\text{(2) Giảm độ tụt ở }\alpha\%\text{ vòng tệ nhất}} \;+\; \lambda_2 \underbrace{\frac{1}{T}\sum_{t=1}^{T} \mathbb{I}(a_t \neq a_{t-1})}_{\text{(3) Giảm tỷ lệ nhảy thuật toán}}$$

- **Mục tiêu 1:** Tối đa hóa độ chính xác trung bình xuyên suốt $T$ vòng.
- **Mục tiêu 2 — $\text{WorstDrop}_{\alpha}$:** Ép hệ thống triệt tiêu các cú sập sâu nhất thay vì để vài vòng tốt che lấp các vòng tụt nặng.
- **Mục tiêu 3:** Giữ tỷ lệ vòng đổi thuật toán ở mức thấp để không làm hỏng trạng thái tích lũy của thuật toán.

**Ràng buộc cận dưới an toàn (Worst-Case Safety Floor):**

$$\min_{t \in \mathcal{T}_{\text{drift}}} \text{Acc}(\pi, t) \;\ge\; \max_{a \in \mathcal{A}} \min_{t \in \mathcal{T}_{\text{drift}}} \text{Acc}(a, t) - \epsilon$$

Đáy accuracy xấu nhất của bộ chọn động trong các cú sốc phân phối không được thấp hơn đáy xấu nhất của thuật toán tĩnh bền bỉ nhất chạy xuyên suốt, với biên dung sai nhỏ $\epsilon \ge 0$.

---

## 5. Khoảng trống nghiên cứu & Giả thuyết cốt lõi

### Khoảng trống nghiên cứu
1. **FL tĩnh thiếu thích nghi:** Mỗi thuật toán tổng hợp chỉ mạnh trên một dạng Non-IID cố định và dễ sụt mạnh khi phân phối đổi pha.
2. **Cổng drift thuần dữ liệu thiếu nhận thức rủi ro:** Chỉ dựa vào $d_t > \tau$ vừa bỏ sót cú chuyển giữa hai kiểu Non-IID nặng, vừa báo động giả khi chuyển sang dữ liệu dễ.
3. **Chọn thuật toán thiếu bằng chứng lịch sử:** Gọi LLM không có dữ liệu đối chiếu dễ chọn thuật toán dưới tối ưu ngay cả khi phát hiện đúng drift.

### Giả thuyết cốt lõi
Kết hợp **3 thành phần** sau sẽ nâng được cận dưới accuracy trong mọi cú sốc phân phối không thấp hơn bất kỳ thuật toán tĩnh nào, đồng thời giữ chi phí gọi LLM trong ngân sách cho phép:
1. **16 tín hiệu trước tổng hợp:** 15 tín hiệu dữ liệu cục bộ + tín hiệu thứ 16 `pre_update_loss` của $w_{t-1}$ đầu vòng.
2. **Cổng drift nhận thức rủi ro:** kết hợp $\tau$ và $\tau_L$ cùng fallback `FedAvg` khi về vùng gần IID.
3. **Standard RAG dẫn đường cho LLM:** truy xuất Top-$K$ kịch bản lịch sử gần nhất kèm bảng hiệu năng thực tế làm ngữ cảnh ra quyết định.
