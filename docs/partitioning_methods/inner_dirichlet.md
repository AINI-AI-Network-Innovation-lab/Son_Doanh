# Nhóm 02 — Label Distribution Skew: `Inner Dirichlet` (Client-wise)

## Lý do chọn thuật toán tối ưu
- Khắc phục nhược điểm trộn lẫn Quantity Skew phụ sinh của `Class-wise Dirichlet`: khóa chặt kích thước tập dữ liệu $|D_k|$ của từng client trước, sau đó rút tỷ lệ nhãn $q_k \sim \mathrm{Dir}_C(\alpha \mathbf{1}_C)$ cho từng client.
- Hỗ trợ tùy chọn `prior_scaled=False/True` để tường minh giữa quy ước $\mathrm{Dir}_C(\alpha \mathbf{1}_C)$ và $\mathrm{Dir}_C(\alpha p)$.

## Công thức
$$P_i(y) \neq P_j(y), \quad P_i(x \mid y) = P_j(x \mid y), \quad q_k \sim \mathrm{Dir}_C(\alpha \mathbf{1}_C)$$

## Chạy demo
```bash
python data-partition/02_label_distribution_skew/inner_dirichlet/demo.py
```
