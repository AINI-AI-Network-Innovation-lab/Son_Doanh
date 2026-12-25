# Nhóm 08 — Temporal / Online / Continual FL: `Staggered Class-Incremental`

## Lý do chọn thuật toán tối ưu
- Mô phỏng trực tiếp bài toán **Federated Class-Incremental Learning (FCIL)** (GLFC / FedWeIT / FedDrift): tập lớp mở rộng qua $T$ pha nối tiếp với tập client hoạt động thay đổi theo từng pha, tạo ra hiện tượng quên kiến thức cũ (*Catastrophic Forgetting*).

## Công thức
$$P_k^{(t)}(x, y) \neq P_k^{(t + \Delta t)}(x, y), \qquad \mathcal{C} = \bigsqcup_{t=1}^{T} \mathcal{C}^{(t)}$$

## Chạy demo
```bash
python data-partition/08_temporal_continual_fl/staggered_class_incremental/demo.py
```
