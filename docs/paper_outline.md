# Paper Outline

> Khung sườn tổng thể chuẩn 6 phần theo cấu trúc các bài báo FL tiêu biểu như IEEE TAI, ICML và CVPR. Sẵn sàng để chuyển thành các mục `\section` và `\subsection` trên Overleaf.

---

## Title & Abstract
- **Title:** Tiêu đề ngắn gọn, nêu bật bài toán chọn thuật toán tổng hợp động trong Học liên kết chịu sốc phân phối.
- **Abstract:** Tóm tắt 150 đến 250 từ theo đúng 4 nhịp:
  1. Bối cảnh phân phối dữ liệu thay đổi động theo thời gian tại các client trong FL.
  2. Hạn chế của các thuật toán tổng hợp tĩnh và cơ chế phát hiện drift đơn giản.
  3. Khung đề xuất gồm 16 tín hiệu trước tổng hợp, cổng lọc rủi ro và bộ chọn LLM dẫn hướng bởi Standard RAG.
  4. Kết quả định lượng chính về nâng cận dưới độ chính xác và kiểm soát chi phí gọi LLM.

---

## 1. Introduction
- **Bối cảnh thực tế:** Dữ liệu tại client trong FL biến động liên tục theo thời gian, tạo ra các cú sốc phân phối Non-IID giữa các vòng giao tiếp.
- **Khoảng trống nghiên cứu:** Các thuật toán tổng hợp tĩnh chỉ mạnh ở một vài kiểu chia nhất định và tụt mạnh khi phân phối đổi dạng. Các cơ chế kích hoạt đơn giản lại dễ bỏ sót cú sốc hoặc gọi LLM quá dày gây tốn chi phí.
- **Ý tưởng cốt lõi:** Đề xuất khung chọn thuật toán tổng hợp động tại server dựa trên tín hiệu gọn nhẹ trước bước tổng hợp, cổng lọc nhận thức rủi ro và bộ chọn LLM có truy xuất tri thức Standard RAG.
- **Đóng góp chính:** Liệt kê 3 đến 4 đóng góp nổi bật dạng gạch đầu dòng.

---

## 2. Related Work
- **2.1 Client-Side Non-IID Federated Learning:** Các phương pháp điều chuẩn cục bộ tại client như FedProx, SCAFFOLD, MOON.
- **2.2 Server-Side Adaptive Aggregation:** Các phương pháp điều chỉnh trọng số hoặc tối ưu hóa tại server như FedImp, FedAWA, FedDisco, FedAdam, FedTrimmedAvg.
- **2.3 Dynamic FL under Distribution Shift & LLM/RAG-Assisted Selection:** Các hướng xử lý concept drift, phân phối động và hướng ứng dụng LLM kết hợp truy xuất tri thức để chọn cấu hình học máy.

---

## 3. Preliminaries and Problem Formulation
- **3.1 Dynamic Non-IID Federated Learning Setup:** Định nghĩa bài toán FL khi phân phối dữ liệu $\mathcal{D}^{(t)}$ thay đổi theo vòng $t$, tập thuật toán tổng hợp ứng viên $\mathcal{A}$, hàm mục tiêu tối ưu hóa độ chính xác trung bình kết hợp bảo vệ cận dưới $\text{WorstDrop}_\alpha$ và ràng buộc ngân sách gọi LLM.
- **3.2 Empirical Motivation:** Trình bày quan sát thực nghiệm ban đầu bằng biểu đồ để chỉ rõ 2 điểm gãy của cơ chế drift gate thuần tín hiệu dữ liệu:
  - Bỏ sót cú sốc khi chuyển từ kiểu Non-IID này sang kiểu Non-IID khác.
  - Báo động giả gây gọi LLM dư thừa khi dữ liệu chuyển sang gần IID.

---

## 4. Proposed Methodology
- **Overview:** Sơ đồ kiến trúc tổng thể khép kín từ client lên server qua 3 bước chính.
- **4.1 Pre-Aggregation Diagnostic Signals:** Bộ 16 tín hiệu gọn nhẹ trích xuất trước bước tổng hợp, gồm 15 tín hiệu đặc trưng phân phối dữ liệu và tín hiệu thứ 16 là `pre_update_loss` đo trực tiếp mức sốc của mô hình toàn cục trước khi chạy SGD.
- **4.2 Risk-Aware Asymmetric Drift Gate:** Cơ chế kích hoạt kết hợp ngưỡng lệch tín hiệu $\tau$, ngưỡng sốc loss $\tau_L$, và nhánh chuyển thẳng về `FedAvg` khi dữ liệu gần IID để giảm báo động giả.
- **4.3 Standard RAG-Guided LLM Aggregator Selection:** Xây dựng kho tri thức từ 11 kiểu chia với các seed ngẫu nhiên, truy xuất Top-K mẫu gần nhất bằng Standard RAG, đánh giá trạng thái `ood_status` để phân biệt tình huống quen thuộc với tình huống lạ, rồi đưa vào prompt cho LLM chọn thuật toán.
- **4.4 Shock Damping and Algorithm:** Cơ chế giảm xóc khi đổi thuật toán tổng hợp và trình bày mã giả hoàn chỉnh `Algorithm 1`.
- **4.5 Privacy and Complexity Discussion:** Phân tích quyền riêng tư, khẳng định không chia sẻ dữ liệu thô, không dùng tập proxy trên server và chi phí tính toán tăng thêm rất nhỏ.

---

## 5. Experiments
- **5.1 Experimental Setup:**
  - Bộ dữ liệu: CIFAR-10, MNIST và CIFAR-100, huấn luyện độc lập và đánh giá trên tập test chuẩn.
  - Kịch bản biến động: 4 kịch bản động từ nhẹ đến sốc mạnh.
  - Baselines: 3 tầng đối chứng gồm thuật toán tĩnh cơ bản, thuật toán tĩnh nâng cao trong và ngoài danh sách chọn, và các bộ chọn động đối chứng.
  - Chỉ số đánh giá: Độ chính xác trung bình, cận dưới trong cú sốc, $\text{WorstDrop}_\alpha$, tỷ lệ gọi LLM và độ trễ.
- **5.2 Main Results (RQ1):** So sánh hiệu năng tổng thể và cận dưới độ chính xác của phương pháp đề xuất với toàn bộ baseline trên cả 3 bộ dữ liệu.
- **5.3 Ablation Study (RQ2):**
  - Tách từng module đề xuất để đo đóng góp riêng của tín hiệu thứ 16, cổng lọc bất đối xứng, giảm xóc và RAG.
  - Phân tích tìm tập tín hiệu nhỏ nhất không dư thừa.
  - So sánh Standard RAG với baseline Ordinary Euclidean.
- **5.4 Sensitivity Analysis and Stress Tests (RQ3):** Đánh giá độ nhạy với các siêu tham số $\tau$, $\tau_L$ và kiểm thử dưới các kịch bản sốc phân phối khắc nghiệt.
- **5.5 System Cost and Efficiency (RQ4):** Đo chi phí gọi API LLM, độ trễ suy luận trung bình mỗi vòng và chi phí truyền thông.

---

## 6. Conclusion, Limitations, and Future Work
- **Conclusion:** Tóm tắt ngắn gọn giá trị đạt được của khung chọn thuật toán tổng hợp động.
- **Limitations & Future Work:** Nêu thẳng thắn giới hạn hiện tại và các hướng mở rộng tiếp theo.
