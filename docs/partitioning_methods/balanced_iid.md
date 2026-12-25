# Nhóm 01 — IID Baseline: `Balanced IID`

## Lý do chọn thuật toán tối ưu
- Luôn là **mốc kiểm chuẩn (baseline)** bắt buộc để tách chi phí huấn luyện nhiều bước cục bộ (`E` local epochs) khỏi tác động của Non-IID.
- Cài đặt bắt buộc bước **trộn ngẫu nhiên (`shuffle=True`)** trước khi cắt đều, khắc phục lỗi phổ biến khi tập dữ liệu gốc đang xếp theo nhãn (như cảnh báo đối với `IidPartitioner` của `flwr-datasets`).

## Công thức
$$P_i(x, y) \approx P_j(x, y), \quad |D_i| \approx |D_j| = \frac{N}{K}$$

## Chạy demo
```bash
python data-partition/01_iid_baseline/balanced_iid/demo.py
```
