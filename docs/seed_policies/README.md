# Chính Sách Cập Nhật `data_seed` (Seed Policies)

Mỗi policy kế thừa `BaseSeedPolicy` (`common/BaseSeedPolicy.py`), nằm ở từng file riêng trong `common/policies/` và được đăng ký vào `SEED_POLICIES` (alias `POLICIES`) trong `common/seed_policies.py`.

Khi khởi tạo `MyCustomStrategy` ở `server_app.py`, server chọn ngẫu nhiên 1 policy từ `SEED_POLICIES` và áp dụng xuyên suốt từ vòng 1 đến hết quá trình huấn luyện.

## Bảng tổng hợp 8 Seed Policy

| Key trong `SEED_POLICIES` | File triển khai | Tham số mặc định | Quy luật đổi `data_seed` | Ý nghĩa thực nghiệm |
| :--- | :--- | :--- | :--- | :--- |
| `random` | `common/policies/random_policy.py` | `prob=0.3` | Vòng 1 luôn đặt seed = 1; các vòng sau đổi sang `server_round` với xác suất `0.3`. | Biến động phân phối ngẫu nhiên không đoán trước. |
| `period` | `common/policies/periodic_policy.py` | `period=5` | Đổi seed định kỳ mỗi 5 vòng (`1, 6, 11, 16, ...`). | Biến động chu kỳ đều đặn. |
| `fixed` | `common/policies/fixed_seed_policy.py` | `fixed_seed=1` | Giữ nguyên `data_seed = 1` ở mọi vòng. | Baseline tĩnh (không đổi cách chia giữa các vòng). |
| `every_round` | `common/policies/every_round_policy.py` | *(không có)* | Đổi seed ở **mọi vòng** (`1, 2, 3, 4, ...`). | Mức drift cực đại — mỗi vòng 1 cách chia mới. |
| `milestone` | `common/policies/milestone_policy.py` | `milestones=(1, 5, 10, 15, 20)` | Chỉ đổi seed tại các vòng mốc định trước. | Mô phỏng các cú chuyển pha (regime shift) rõ rệt. |
| `random_interval` | `common/policies/random_interval_policy.py` | `min_gap=2, max_gap=6` | Giữ nguyên seed trong khoảng ngẫu nhiên `[2, 6]` vòng rồi mới đổi. | Thời gian ổn định giữa các lần drift có độ dài ngẫu nhiên. |
| `burst` | `common/policies/burst_drift_policy.py` | `stable_len=4, burst_len=2` | Ổn định 4 vòng, sau đó đổi liên tiếp 2 vòng, lặp lại theo chu kỳ. | Mô phỏng các đợt biến động dồn dập xen kẽ giai đoạn ổn định. |
| `decay_random` | `common/policies/decaying_random_policy.py` | `init_prob=0.5, decay=0.9, min_prob=0.05` | Xác suất đổi seed giảm dần theo hàm mũ qua các vòng (`0.5 * 0.9^(r-1)`, sàn `0.05`). | Hệ thống nhiễu mạnh lúc đầu rồi dần ổn định về sau. |

## Cách thêm một policy mới

1. Tạo file mới trong `common/policies/<ten_policy>.py`, kế thừa `BaseSeedPolicy` và cài đặt `__call__(self, server_round: int, current_seed: int) -> int`.
2. Export class trong `common/policies/__init__.py`.
3. Đăng ký key vào `SEED_POLICIES` trong `common/seed_policies.py`.
