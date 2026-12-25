# `rare_class_isolated` — Rare-Class Isolated Partitioner (Scenario S4)

- **File:** `common/partitioners/rare_class_isolated.py`
- **Class:** `RareClassIsolatedPartitioner()`
- **Cơ chế:** 20% số client (1–2 client) độc quyền nắm giữ 2 lớp hiếm (mỗi lớp lấy khoảng 25% số mẫu, tối thiểu 40 mẫu); 80% client còn lại chia đều 8 lớp phổ biến.
- **Đặc trưng:** Kiểm tra xem thuật toán tổng hợp có bị bỏ rơi client giữ lớp hiếm (ít mẫu) hay không.
