# Experimental Design (Thiết kế thực nghiệm)

Thực nghiệm nhằm **kiểm chứng giả thuyết** và loại trừ khả năng kết quả tốt do ngẫu nhiên, không phải để "khoe số đẹp".

## 1. Định hướng bằng Research Questions (RQs)

Neo toàn bộ bảng biểu và đồ thị vào 3–4 câu hỏi cụ thể:

- **RQ1 (Main Results):** Hiệu năng tổng thể so với các baselines ra sao?
- **RQ2 (Ablation):** Từng thành phần đề xuất đóng góp bao nhiêu?
- **RQ3 (Sensitivity / Robustness):** Phương pháp nhạy cảm thế nào với siêu tham số hoặc điều kiện khắc nghiệt?
- **RQ4 (Efficiency):** Đánh đổi về chi phí tính toán, bộ nhớ, thời gian chạy hoặc chi phí giao tiếp là gì?

## 2. Dữ liệu & Chia tập không rò rỉ (No Data Leakage)

- Đánh giá trên ít nhất **2–3 bộ dữ liệu** (kết hợp benchmark công khai để so sánh công bằng với văn liệu và dữ liệu thực tế nếu có).
- Cách chia train/val/test phải phản ánh đúng kịch bản triển khai (ví dụ: chia theo mốc thời gian với chuỗi thời gian; chia theo người dùng/thiết bị để tránh trùng lặp).
- Mọi bước tiền xử lý (chuẩn hóa, chọn đặc trưng, ...) **chỉ được fit trên tập train**.

## 3. Baselines đủ 3 tầng

1. **Tầng 1 — Kinh điển / đơn giản:** làm mốc sàn (lower bound).
2. **Tầng 2 — Tiêu chuẩn công nghiệp:** phương pháp đang dùng rộng rãi.
3. **Tầng 3 — SOTA gần nhất:** 2–3 phương pháp mới nhất trong 2–3 năm gần đây.

> Mọi baseline phải được tinh chỉnh siêu tham số công bằng trên cùng tập validation.

## 4. Chỉ số đánh giá (Metrics) sát thực tế

- Không dùng duy nhất Accuracy khi dữ liệu mất cân bằng; ưu tiên **F1-score**, **PR-AUC**, hoặc metric gắn với chi phí sai sót thực tế.
- Luôn kèm chỉ số hệ thống với nghiên cứu ứng dụng: latency, throughput, RAM/VRAM, hoặc chi phí giao tiếp.

## 5. Ablation Study & Độ tin cậy thống kê

- **Ablation Study:** lần lượt bỏ hoặc thay thế từng module đề xuất để chứng minh đóng góp thực sự của từng phần.
- **Đa hạt giống (Multi-seed):** chạy lặp 3–5 random seeds, báo cáo dạng $\text{mean} \pm \text{std}$.
- **Kiểm định thống kê:** dùng paired t-test hoặc Wilcoxon signed-rank test khi mức cải thiện nhỏ.
