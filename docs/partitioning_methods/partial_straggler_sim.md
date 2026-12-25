# Nhóm 11 — Participation & Infrastructure: `Partial Participation & Straggler Simulator`

## Lý do chọn thuật toán tối ưu
- Tái hiện trực tiếp hai nguồn méo phân phối hiệu dụng ở tầng hệ thống (FedProx / FedScale): chỉ chọn tỷ lệ nhỏ $k_r \in (0, 1]$ client mỗi vòng và hiện tượng máy chậm (*Stragglers*) chạy thiếu epoch ($E_k^{(t)} < E$) hoặc rớt mạng.

## Công thức
$$\tilde{P}^{(t)}(x, y) = \sum_{k \in S_t} w_k^{(t)} P_k(x, y)$$

## Chạy demo
```bash
python data-partition/11_participation_infrastructure/partial_straggler_sim/demo.py
```
