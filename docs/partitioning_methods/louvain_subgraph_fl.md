# Nhóm 12 — Graph & Incomplete Multimodal FL: `Louvain Community Subgraph Split`

## Lý do chọn thuật toán tối ưu
- Khác với chia nút đồ thị thuần bằng Dirichlet (làm vỡ nát cấu trúc lân cận cục bộ), phân cụm cộng đồng **Louvain** (OpenFGL — Li et al., 2025) giữ được tính gắn kết nội bộ trong từng đồ thị con $G_k$ đồng thời tái hiện đúng hiện tượng đứt cạnh xuyên client ($E_{\text{cross}}$) và bất đồng nhất cấu trúc.

## Công thức
$$G = (V, E) \longrightarrow \{G_k = (V_k, E_k)\}_{k=1}^{K}, \qquad E_{\text{cross}} = \{(u, v) \in E : c(u) \neq c(v)\}$$

## Chạy demo
```bash
python data-partition/12_graph_multimodal_fl/louvain_subgraph_fl/demo.py
```
