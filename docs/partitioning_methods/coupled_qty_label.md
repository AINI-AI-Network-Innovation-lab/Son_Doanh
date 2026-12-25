# `coupled_qty_label` — Coupled Quantity-Label Skew Partitioner (Scenario S5)

- **File:** `common/partitioners/coupled_qty_label.py`
- **Class:** `CoupledQtyLabelPartitioner(min_size=100)`
- **Cơ chế:** Phân bổ cỡ mẫu theo quy luật Power-Law ($k^{-0.9}$) đồng thời gắn tham số Dirichlet tăng dần theo `geomspace(0.08, 2.0, K)` — client nhiều dữ liệu nhất có $\alpha$ nhỏ nhất (lệch nhãn nặng nhất).
- **Đặc trưng:** Gây bẫy trực tiếp cho FedAvg truyền thống (trọng số tỷ lệ cỡ mẫu sẽ ưu tiên đúng những client lệch nhãn nặng nhất).
