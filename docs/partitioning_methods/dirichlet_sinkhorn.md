# Nhóm 10 — Optimization / OT / Mixed-Skew: `Dirichlet-Sinkhorn (IPF / DSCA 2026)`

## Lý do chọn thuật toán tối ưu
- Giải quyết triệt để **cả 3 nhược điểm kinh điển của Dirichlet**: xóa sạch Quantity Skew phụ sinh ($\mathrm{CV}(|D_k|) = 0$), triệt tiêu thiên lệch thứ tự lớp của `self_balancing=True`, và sử dụng trọn vẹn 100% mẫu dữ liệu.

## Công thức
$$M_{c,k} \leftarrow M_{c,k}\frac{N_c}{\sum_j M_{c,j}}, \qquad M_{c,k} \leftarrow M_{c,k}\frac{N/K}{\sum_i M_{i,k}}$$

## Chạy demo
```bash
python data-partition/10_optimization_ot_mixed_skew/dirichlet_sinkhorn/demo.py
```
