# Các Phương Pháp Chia Dữ Liệu (Partitioning Methods)

Toàn bộ 11 partitioner đang dùng trong hệ thống kế thừa `BasePartitioner` (`common/BasePartitioner.py`), đặt tại `common/partitioners/` và đăng ký trong `PARTITIONERS` ở `common/partition_methods.py`.

## 11 Partitioner đang đăng ký trong `PARTITIONERS`

| Key trong `PARTITIONERS` | File triển khai | Tài liệu | Mô tả ngắn |
| :--- | :--- | :--- | :--- |
| `balanced_iid` | `common/partitioners/balanced_iid.py` | [balanced_iid.md](./balanced_iid.md) | Trộn đều và cắt bằng nhau cho mọi client (IID baseline). |
| `inner_dirichlet` | `common/partitioners/inner_dirichlet.py` | [inner_dirichlet.md](./inner_dirichlet.md) | Cỡ mẫu bằng nhau, lệch nhãn theo Dirichlet theo từng client. |
| `classwise_dirichlet` | `common/partitioners/classwise_dirichlet.py` | [classwise_dirichlet.md](./classwise_dirichlet.md) | Dirichlet cổ điển theo từng lớp (có retry đảm bảo cỡ tối thiểu). |
| `pathological_k2` | `common/partitioners/pathological_k2.py` | [pathological_k2.md](./pathological_k2.md) | Mỗi client chỉ giữ đúng 2 lớp (Pathological Non-IID). |
| `majority_skew` | `common/partitioners/majority_skew.py` | [majority_skew.md](./majority_skew.md) | 70% client chia sẻ cùng 2 lớp đa số; 30% client còn lại cân bằng. |
| `rare_class_isolated` | `common/partitioners/rare_class_isolated.py` | [rare_class_isolated.md](./rare_class_isolated.md) | 20% client độc quyền sở hữu 2 lớp hiếm. |
| `log_normal_quantity` | `common/partitioners/log_normal_quantity.py` | [log_normal_quantity.md](./log_normal_quantity.md) | Lệch số lượng mẫu theo phân phối Log-Normal, nhãn trộn đều. |
| `coupled_qty_label` | `common/partitioners/coupled_qty_label.py` | [coupled_qty_label.md](./coupled_qty_label.md) | Lệch cỡ mẫu Power-Law đi kèm lệch nhãn mạnh nhất ở client lớn nhất. |
| `fds_embedding` | `common/partitioners/fds_embedding.py` | [fds_embedding.md](./fds_embedding.md) | Phân cụm k-means trên đặc trưng ảnh (6-D RGB mean/std) + Dirichlet. |
| `dirichlet_sinkhorn` | `common/partitioners/dirichlet_sinkhorn.py` | [dirichlet_sinkhorn.md](./dirichlet_sinkhorn.md) | Sinkhorn-Knopp IPF: lệch nhãn Dirichlet nhưng cỡ mẫu bằng nhau tuyệt đối. |
| `left_tail_overfit` | `common/partitioners/left_tail_overfit.py` | [left_tail_overfit.md](./left_tail_overfit.md) | 20% client chỉ giữ tối đa 40 mẫu thuộc duy nhất 1 lớp. |

## Tài liệu tham khảo mở rộng (lưu từ bộ khảo sát 12 nhóm Non-IID)

- [cluster_label_swapping.md](./cluster_label_swapping.md)
- [entity_keyed_natural.md](./entity_keyed_natural.md)
- [two_level_dirichlet.md](./two_level_dirichlet.md)
- [staggered_class_incremental.md](./staggered_class_incremental.md)
- [shapley_importance_vfl.md](./shapley_importance_vfl.md)
- [partial_straggler_sim.md](./partial_straggler_sim.md)
- [louvain_subgraph_fl.md](./louvain_subgraph_fl.md)
