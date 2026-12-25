# `classwise_dirichlet` — Classwise Dirichlet Partitioner

- **File:** `common/partitioners/classwise_dirichlet.py`
- **Class:** `ClasswiseDirichletPartitioner(alpha=0.25, min_size=20)`
- **Cơ chế:** Với mỗi lớp $c$, lấy vector tỷ lệ từ $\mathrm{Dir}_K(\alpha)$ để phân bổ mẫu của lớp $c$ cho $K$ client (kèm tối đa 25 lần thử lại để mỗi client có ít nhất `min_size` mẫu).
- **Đặc trưng:** Tạo đồng thời lệch nhãn mạnh và lệch nhẹ số lượng mẫu giữa các client; $\alpha$ càng nhỏ thì độ Non-IID càng cao.
