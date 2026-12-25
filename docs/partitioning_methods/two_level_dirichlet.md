# Nhóm 07 — Hierarchical & Client Clustering: `Two-Level Hierarchical Dirichlet`

## Lý do chọn thuật toán tối ưu
- Bắt buộc cho **Hierarchical FL (Cloud → Edge → Device)**: nếu chỉ chia Dirichlet 1 tầng rồi gom ngẫu nhiên về trạm biên, độ lệch liên trạm sẽ bị tự triệt tiêu.
- Kiểm soát độc lập độ lệch liên trạm biên ($\alpha_{\text{server}}$) và nội trạm ($\alpha_{\text{client}}$), có cơ chế chống sinh máy con rỗng mẫu (`min_samples`).

## Công thức
$$p_c^{(\text{edge})} \sim \mathrm{Dir}_M(\alpha_{\text{server}} \mathbf{1}_M), \qquad p_c^{(\text{client}\mid m)} \sim \mathrm{Dir}_{K_m}(\alpha_{\text{client}} \mathbf{1}_{K_m})$$

## Chạy demo
```bash
python data-partition/07_hierarchical_clustering/two_level_dirichlet/demo.py
```
