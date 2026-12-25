# Nhóm 06 — Natural / Realistic Partition: `Entity-Keyed Natural` (FLamby / LEAF / FeTS++)

## Lý do chọn thuật toán tối ưu
- Giữ nguyên cấu trúc thực tế theo thực thể vật lý (`user_id`, `hospital_id`, `scanner_id`), bảo toàn đồng thời lệch nhãn, lệch đặc trưng và lệch cỡ mẫu ngoài đời.
- Hỗ trợ cơ chế tách mở rộng kiểu **FeTS++** (tách đôi các bệnh viện lớn nhất theo trung vị một biến phụ liên tục như thể tích khối u) để tăng số lượng client mà không phá vỡ tính hữu cơ.

## Công thức
$$D_k = \{(x, y) \in D : \text{entity\_id}(x) = k\}$$

## Chạy demo
```bash
python data-partition/06_natural_realistic_partition/entity_keyed_natural/demo.py
```
