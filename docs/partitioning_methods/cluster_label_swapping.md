# Nhóm 05 — Concept Shift / Drift: `Cluster-wise Label Swapping`

## Lý do chọn thuật toán tối ưu
- Là bài kiểm thử tiêu chuẩn (CFL — Sattler et al. 2020; IFCA — Ghosh et al. 2020) cho **Clustered FL** và **Personalized FL**, áp dụng trực tiếp được lên mọi tập phân loại `(X, y)` sẵn có.
- Giữ phân phối đầu vào $P_i(x) \approx P_j(x)$ nhưng tạo xung đột trực tiếp ở ánh xạ hậu nghiệm $P_i(y \mid x) \neq P_j(y \mid x)$ qua $M$ cụm hoán vị nhãn $\pi_m$.

## Công thức
$$P_i(x) \approx P_j(x), \quad y_k^{\text{local}} = \pi_{m(k)}(y) \implies P_i(y \mid x) \neq P_j(y \mid x)$$

## Chạy demo
```bash
python data-partition/05_concept_shift/cluster_label_swapping/demo.py
```
