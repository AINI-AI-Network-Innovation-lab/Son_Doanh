# Các Phép Biến Đổi Dữ Liệu Tại Client (Transform Methods)

Mỗi phép biến đổi kế thừa `BaseTransform` (`common/BaseTransform.py`), nằm ở từng file riêng trong `common/transforms/` và được đăng ký vào `TRANSFORM` trong `common/transform_methods.py`.

## Bảng tổng hợp 5 Transform

| Key trong `TRANSFORM` | File triển khai | Tham số mặc định | Tác động lên dữ liệu | Ý nghĩa thực nghiệm |
| :--- | :--- | :--- | :--- | :--- |
| `identity` | `common/transforms/identity.py` | *(không có)* | Giữ nguyên batch (không biến đổi). | Dữ liệu sạch mặc định. |
| `gaussian_noise_graded` | `common/transforms/gaussian_noise_graded.py` | `std=0.1, max_std=0.16` | Cộng nhiễu Gaussian tỷ lệ theo `partition_id` ($\sigma_k = 0.16 \cdot \frac{k+1}{K}$). | Mô phỏng chất lượng cảm biến khác nhau giữa các thiết bị. |
| `rotation_clusters` | `common/transforms/rotation_clusters.py` | `default_k=1` | Xoay ảnh 0° / 90° / 180° / 270° theo nhóm `partition_id % 4`. | Mô phỏng 4 cụm góc chụp khác nhau (covariate shift). |
| `brightness_contrast_shift` | `common/transforms/brightness_contrast_shift.py` | `contrast=1.15, brightness=0.08` | Dịch độ sáng & độ tương phản tuyến tính theo `partition_id`. | Mô phỏng điều kiện ánh sáng khác nhau giữa các client. |
| `heterogeneous_label_noise` | `common/transforms/heterogeneous_label_noise.py` | `affected_frac=0.4, flip_prob=0.30` | Đảo ngẫu nhiên 30% nhãn trên 40% client đầu tiên. | Mô phỏng nhiễu nhãn không đồng nhất (noisy clients). |

## Cơ chế bật / tắt hiện tại

- Mặc định trong `pyproject.toml` của cả 20 thuật toán là:
  ```toml
  enable-random-transform = false
  ```
  → `load_data` luôn dùng `TRANSFORM["identity"]` (chưa áp dụng biến đổi dữ liệu).
- Khi muốn bật lại cơ chế bốc random transform theo `t_seed = data_seed * 100 + partition_id`, đổi thành `enable-random-transform = true` trong `pyproject.toml` hoặc chạy:
  ```bash
  flwr run . --run-config "enable-random-transform=true"
  ```
