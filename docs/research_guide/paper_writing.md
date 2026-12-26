# Cấu Trúc & Thứ Tự Viết Paper (Chuẩn IMRaD)

Không nên viết bài báo tuần tự từ trên xuống (Title → Conclusion). Câu chuyện của bài báo phụ thuộc vào kết quả thực nghiệm, vì vậy quy trình hiệu quả nhất là **viết từ lõi ra ngoài** theo 6 bước:

## Bước 1 — Chốt bảng biểu, đồ thị và kết quả chính
- Thực hiện ngay sau khi chạy xong thực nghiệm.
- Tổng hợp bảng **Main Results**, bảng **Ablation Study**, và các biểu đồ trực quan.
- Dựa vào số liệu để chốt luận điểm mạnh nhất — mọi đoạn văn viết sau đó đều phải phục vụ cho các bảng/hình này.

## Bước 2 — Viết Problem Formulation và Methodology
- Trình bày khung bài toán và phương pháp theo logic **tổng quan → chi tiết** (nên có 1 sơ đồ kiến trúc tổng thể ở đầu mục).
- Đảm bảo mọi ký hiệu toán học khớp tuyệt đối với bảng biểu và mã nguồn.

## Bước 3 — Viết Experiments, Analysis và Error Analysis
- Mô tả gọn cấu hình thực nghiệm (dataset, baselines, metrics, phần cứng, siêu tham số) để đảm bảo khả năng tái lập.
- Không đọc lại số trong bảng; tập trung giải thích **tại sao** phương pháp vượt trội.
- Bổ sung **Error Analysis**: khi nào mô hình sai và giới hạn hiện tại là gì.

## Bước 4 — Viết Introduction (Cấu trúc phễu 4 đoạn)
1. **Bối cảnh & tầm quan trọng** của bài toán thực tế.
2. **Hạn chế / khoảng trống** của các phương pháp hiện tại.
3. **Ý tưởng cốt lõi** và trực giác giải quyết vấn đề.
4. **3–4 đóng góp chính** dạng gạch đầu dòng kèm con số cải thiện nổi bật.

## Bước 5 — Viết Related Work theo hướng tổng hợp
- Không liệt kê rời rạc kiểu *"A làm X, B làm Y"*.
- Nhóm các công trình trước theo **2–3 hướng tiếp cận chính**, nêu ưu/nhược điểm chung của từng nhóm.
- Kết thúc mỗi nhóm bằng 1 câu chỉ rõ nghiên cứu của bạn khác biệt hoặc khắc phục điểm yếu đó ở đâu.

## Bước 6 — Viết Abstract, Conclusion và chốt Title
- Viết sau cùng khi toàn bài đã ổn định.
- **Abstract (150–250 từ)** gồm đúng 4 nhịp: *Bối cảnh → Khoảng trống → Phương pháp đề xuất → Kết quả định lượng chính*.
- **Conclusion:** tóm tắt giá trị đạt được, nêu thẳng thắn giới hạn (**Limitations**) và hướng mở rộng (**Future Work**).
