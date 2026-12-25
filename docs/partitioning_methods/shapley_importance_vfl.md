# Nhóm 09 — Vertical FL & FTL: `Feature-Importance Column Split` (VertiBench)

## Lý do chọn thuật toán tối ưu
- Khác với chia cột ngẫu nhiên làm san phẳng giá trị thông tin một cách phi thực tế, cách chia theo **tầm quan trọng thuộc tính** (VertiBench — Wu et al., 2024) kiểm soát chặt độ bất đối xứng thông tin giữa các bên qua phân phối $\mathrm{Dir}_M(\alpha)$.
- Giữ chung danh sách mẫu (đối soát ID qua PSI), cắt dọc các cột thuộc tính rời nhau và chỉ định rõ `Active Party` nắm cột nhãn $y$.

## Công thức
$$\mathcal{F} = \bigsqcup_{m=1}^{M} \mathcal{F}_m, \qquad \sum_{j \in \mathcal{F}_m} I(x_j; y) \approx p_m, \quad p \sim \mathrm{Dir}_M(\alpha \mathbf{1}_M)$$

## Chạy demo
```bash
python data-partition/09_vertical_fl_ftl/shapley_importance_vfl/demo.py
```
