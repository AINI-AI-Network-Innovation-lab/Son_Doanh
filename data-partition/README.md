# `data-partition` — Thư viện Mô phỏng 12 Nhóm Phân chia Dữ liệu Non-IID trong Federated Learning

Bộ thư viện gọn nhẹ, chạy ngay trên CPU, cài đặt **12 nhóm phân chia dữ liệu Non-IID** theo phân loại trong *Khảo Sát Data Partitioning FL.pdf* và *Bao_Cao_Phan_Loai_NonIID_FL.html*. Mỗi nhóm chọn **1 thuật toán tối ưu nhất** và tổ chức theo cấu trúc 2 cấp (`<nhóm>/<thuật_toán>/`) để dễ mở rộng về sau.

## Bảng tra cứu nhanh 12 thuật toán tối ưu

| STT | Nhóm Non-IID | Thuật toán tối ưu đã chọn | Trục biến dạng chính | Lý do chọn |
| :-: | :--- | :--- | :--- | :--- |
| 01 | `01_iid_baseline` | `balanced_iid` | IID Baseline | Luôn trộn đều (`shuffle=True`) trước khi cắt, tránh lỗi dữ liệu chưa trộn. |
| 02 | `02_label_distribution_skew` | `inner_dirichlet` | Label Skew $P_k(y)$ | Khóa cỡ mẫu trước khi chia nhãn $\mathrm{Dir}_C(\alpha)$, tách sạch khỏi Quantity Skew phụ sinh. |
| 03 | `03_quantity_skew` | `log_normal` | Quantity Skew $\|D_k\|$ | Luôn dương, tạo đuôi lệch phải mượt, không sinh client 0 mẫu như Dirichlet cỡ mẫu gốc. |
| 04 | `04_feature_distribution_skew` | `fds_embedding_clustering` | Feature Skew $P_k(x)$ | Không cần nhãn (Label-Free, NeurIPS 2026), giữ sạch dữ liệu thô, không biến dạng ảnh. |
| 05 | `05_concept_shift` | `cluster_label_swapping` | Concept Shift $P_k(y\mid x)$ | Bài test chuẩn CFL/IFCA, giữ nguyên $P(x)$ nhưng tạo xung đột trực tiếp ở $P(y\mid x)$. |
| 06 | `06_natural_realistic_partition` | `entity_keyed_natural` | Đa chiều hữu cơ nguồn thật | Chia trực tiếp theo khóa thực thể (FLamby/LEAF), hỗ trợ tách mở rộng kiểu FeTS++. |
| 07 | `07_hierarchical_clustering` | `two_level_dirichlet` | Liên cụm & Nội cụm (Edge) | Bảo toàn đồng thời độ lệch liên trạm biên ($\alpha_{\text{server}}$) và nội trạm ($\alpha_{\text{client}}$). |
| 08 | `08_temporal_continual_fl` | `staggered_class_incremental` | Biến động theo thời gian $t$ | Mô phỏng mở lớp tuần tự qua $T$ pha (FCIL / GLFC / FedWeIT) và quên kiến thức cũ. |
| 09 | `09_vertical_fl_ftl` | `shapley_importance_vfl` | Cắt dọc cột thuộc tính $\mathcal{F}_k$ | Chia cột theo tầm quan trọng đặc trưng kiểu VertiBench ($\mathrm{Dir}_M(\alpha)$), tránh chia đều phi thực tế. |
| 10 | `10_optimization_ot_mixed_skew` | `dirichlet_sinkhorn` | Tối ưu OT / Đẳng kích thước | Lặp Sinkhorn-Knopp (IPF / DSCA 2026): $\mathrm{CV}(\|D_k\|) = 0$, không thiên lệch thứ tự lớp, dùng hết 100% mẫu. |
| 11 | `11_participation_infrastructure` | `partial_straggler_sim` | Tham gia thấp & Stragglers | Tái hiện $\tilde{P}^{(t)}(x,y)$ khi tham gia một phần ($k_r$) kèm máy chậm chạy thiếu epoch / rớt mạng. |
| 12 | `12_graph_multimodal_fl` | `louvain_subgraph_fl` | Đồ thị & Đứt cạnh $E_{\text{cross}}$ | Phân cụm cộng đồng Louvain (OpenFGL) giữ cấu trúc lân cận nội bộ và đo tỷ lệ cạnh bị cắt. |

## Cài đặt & Chạy kiểm thử toàn bộ 12 demo

```bash
pip install -r data-partition/requirements.txt
python data-partition/run_all_demos.py
```

Hoặc chạy lẻ từng thuật toán:

```bash
python data-partition/10_optimization_ot_mixed_skew/dirichlet_sinkhorn/demo.py
```
