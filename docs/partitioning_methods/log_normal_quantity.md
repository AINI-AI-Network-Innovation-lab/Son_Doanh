# Nhóm 03 — Quantity Skew: `Log-Normal Quantity Split`

## Lý do chọn thuật toán tối ưu
- Khác với `Dirichlet Quantity Split` gốc dễ làm nhiều client rơi về 0 mẫu khi $K$ lớn, phân phối **Log-Normal** luôn dương, tạo đuôi lệch phải mượt và tách bạch hoàn toàn lệch cỡ mẫu khỏi lệch nhãn ($P_k(y) \approx P(y)$).

## Công thức
$$s_k \sim \mathrm{LogNormal}(0, \sigma^2), \quad |D_k| = n_{\min} + \left\lfloor (N - K n_{\min}) \frac{s_k}{\sum_j s_j} \right\rfloor$$

## Chạy demo
```bash
python data-partition/03_quantity_skew/log_normal/demo.py
```
