# `pathological_k2` — Pathological K-Classes Partitioner

- **File:** `common/partitioners/pathological_k2.py`
- **Class:** `PathologicalK2Partitioner(classes_per_client=2)`
- **Cơ chế:** Gán cố định cho mỗi client đúng `classes_per_client` lớp (mặc định 2 lớp) theo vòng tròn các lớp đã xáo trộn, sau đó chia đều mẫu của mỗi lớp cho các client sở hữu lớp đó.
- **Đặc trưng:** Non-IID cực đoan theo kiểu McMahan et al. (2017) — mỗi client thiếu tới 80% số lớp.
