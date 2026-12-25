# `majority_skew` — Majority Skew Partitioner (Scenario S3)

- **File:** `common/partitioners/majority_skew.py`
- **Class:** `MajoritySkewPartitioner()`
- **Cơ chế:** 70% số client cùng chia sẻ 80% dữ liệu của 2 lớp đa số; 30% client còn lại giữ 20% còn lại của 2 lớp đó cùng toàn bộ 8 lớp khác.
- **Đặc trưng:** Kiểm tra khả năng chống thiên lệch về nhóm client đông đảo lặp lại cùng phân phối nhãn.
