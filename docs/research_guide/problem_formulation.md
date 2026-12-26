# Problem Formulation (Mô hình hóa bài toán)

Mục tiêu là chuyển một bài toán thực tế mơ hồ thành phát biểu toán học/hình thức rõ ràng để mọi phương pháp được đánh giá trên cùng một tiêu chuẩn.

## 1. Định nghĩa thực thể & không gian dữ liệu

- Xác định rõ không gian đầu vào $\mathcal{X}$, đầu ra $\mathcal{Y}$, tập dữ liệu hoặc môi trường tương tác $\mathcal{D}$.
- Thống nhất hệ thống ký hiệu (notation) xuyên suốt toàn bài và khớp với mã nguồn.

## 2. Ràng buộc thực tế (Constraints & Assumptions)

- Yếu tố quyết định tính thuyết phục của nghiên cứu ứng dụng — trả lời câu hỏi *"vì sao không dùng thẳng các mô hình SOTA hiện có?"*.
- Nêu rõ giới hạn từ bối cảnh thực tế:
  - Dữ liệu lệch nhãn nặng hoặc phân phối không đồng nhất (Non-IID).
  - Giới hạn độ trễ suy luận (latency), băng thông truyền tải, hoặc bộ nhớ/tính toán trên thiết bị biên.

## 3. Hàm mục tiêu (Objective Function)

Viết tường minh bài toán tối ưu cần giải, thường ở dạng tối ưu hóa có ràng buộc:

$$\min_{\theta} \; \mathcal{L}_{\text{task}}(f_{\theta}(\mathcal{X}), \mathcal{Y}) + \lambda \, \mathcal{R}(\theta) \quad \text{s.t.} \quad g_i(\theta) \le c_i$$

## 4. Khoảng trống nghiên cứu & Giả thuyết (Gap & Hypothesis)

- **Gap:** Chỉ rõ điểm gãy của các phương pháp hiện tại khi đặt vào các ràng buộc trên.
- **Hypothesis:** Phát biểu giả thuyết cốt lõi theo cấu trúc: *"Nếu đưa cơ chế A vào để xử lý ràng buộc B, hiệu năng/chi phí sẽ cải thiện theo hướng C."*
