# `left_tail_overfit` — Left-Tail Overfit Partitioner (Scenario M5)

- **File:** `common/partitioners/left_tail_overfit.py`
- **Class:** `LeftTailOverfitPartitioner(alpha=0.5, max_tail_samples=40)`
- **Cơ chế:** Bắt đầu bằng chia `inner_dirichlet(alpha=0.5)`, sau đó cắt gọn 20% client đầu sao cho mỗi client này chỉ còn tối đa 40 mẫu thuộc duy nhất 1 lớp chiếm ưu thế.
- **Đặc trưng:** Mô phỏng các client cực nhỏ dễ overfit cục bộ (loss rất thấp nhưng gradient nhiễu/lệch mạnh).
