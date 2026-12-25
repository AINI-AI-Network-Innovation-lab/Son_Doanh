# Nhóm 04 — Feature Distribution Skew: `FDS Embedding Clustering` (NeurIPS 2026)

## Lý do chọn thuật toán tối ưu
- Không làm bẩn ảnh như cộng nhiễu Gaussian và không gây trượt sang Concept Shift như xoay 180° chữ số '6' → '9'.
- **Không cần nhãn (Label-Free)**: phân cụm trực tiếp trên vector nhúng (ví dụ DINOv2 / UMAP / đặc trưng ảnh) rồi gán các cụm đặc trưng về client qua Dirichlet — chạy được cho cả Segmentation, Detection và SSL.

## Công thức
$$P_i(x) \neq P_j(x), \quad z_i = \phi(x_i) \xrightarrow{\text{K-Means}} g \in \{1,\dots,G\}, \quad p_g \sim \mathrm{Dir}_K(\alpha \mathbf{1}_K)$$

## Chạy demo
```bash
python data-partition/04_feature_distribution_skew/fds_embedding_clustering/demo.py
```
