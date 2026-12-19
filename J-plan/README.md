# J-Plan: Server-Side Drift-Gated LLM Selection & Instant IID Anchor Reset (`w_iid`)

Nhánh Git: `feat/j-plan-drift-gated-fl`

## 1. Kiến trúc hệ thống (Server-side Drift Gate — Trễ 0 vòng)

- **Clients:** Chỉ tính 15 tín hiệu cục bộ riêng tư ở đầu vòng (`~60 bytes/client`, không gửi dữ liệu thô, không giao tiếp với Claude).
- **Server (`SignalDriftDetector` trong `llm_selector/drift_gate.py`):**
  1. Gom 15 tín hiệu thành vector tóm tắt 60 chiều (`mean/std/min/max`) và chuẩn hóa z-score theo thống kê tập 550 mẫu.
  2. Lưu mốc tham chiếu $\mathbf{s}_{\text{ref}}$ (`480 bytes` RAM) và tính độ dịch chuyển $d_t = \text{RMS}(\tilde{\mathbf{s}}_t - \tilde{\mathbf{s}}_{\text{ref}})$ trong `< 1 ms`.
  3. So sánh với ngưỡng thực nghiệm **$\tau = 0.90$** (92.2% TPR / 95.0% TNR trên 550 mẫu):
     - **$d_t \le \tau$:** Không gọi Claude API (`0` token), giữ nguyên thuật toán hiện tại và giữ nguyên trọng số $w_{\text{global}}$.
     - **$d_t > \tau$ (hoặc vòng 1):** Server gọi Claude API chọn thuật toán mới $a^*_t$, cập nhật $\mathbf{s}_{\text{ref}} \leftarrow \mathbf{s}_t$, và **thay ngay `arrays = w_iid` TRƯỚC `configure_train()`** (trễ 0 vòng!).
- **Bộ trọng số nền $w_{\text{iid}}$:** Được train trước bằng `FedAvg` trên `balanced_iid + identity` (mặc định 5 vòng), lưu cache dùng chung cho toàn bộ thuật toán đối chứng (`ClaudeSelector`, `FedAvg`, `MOON`, `T1..T6`).

## 2. Cấu hình thực nghiệm chuẩn (CIFAR-10)

- **Dữ liệu:** CIFAR-10 (`50.000` train / `10.000` test sạch, $K = 10$ clients).
- **Lịch chuyển pha (`--schedule-mode block --phase-len 5`):** Mỗi kiểu Non-IID `(partition, transform)` giữ cố định trong **$n$ vòng ngẫu nhiên ($n \in [2, 5]$)** rồi tự đổi sang tổ hợp mới khác hẳn (bốc không hoàn lại) $\to$ Server không thể đoán trước thời điểm đổi pha, buộc phải dựa vào Drift Gate.
- **Đối chứng:** `ClaudeSelector (Drift-Gated + w_iid)` đối đầu trực tiếp với **2 thuật toán mạnh nhất khi chạy lẻ: `FedImp` và `FedAWA`** (tổng 3 ứng viên, chạy xong rất nhanh ~15–20 phút trên Kaggle GPU T4!).

## 3. Chạy trên Kaggle (Khuyên dùng)

Mở/Import file [kaggle_j_plan_drift_gated_fl.ipynb](kaggle_j_plan_drift_gated_fl.ipynb) lên Kaggle:
1. Bật **Internet = ON**, **Accelerator = GPU T4 / P100**, và **Persistence = Files only** (để giữ cache/checkpoint giữa các phiên).
2. Vào **Add-ons → Secrets** thêm **`ANTHROPIC_API_KEY`** (key MiraiAPI / Anthropic) và tick chọn cho notebook.
3. Chạy từ Cell 1 đến Cell 7 (hoặc **Save Version → Save & Run All** để chạy ngầm).
4. Kết quả sạch (chỉ gồm biểu đồ `.png` + bảng chọn thuật toán `.csv`) được xuất ra `/kaggle/working/j_plan_charts_and_tables.zip`.

## 4. Chạy trực tiếp bằng CLI (Local GPU / Colab / Kaggle)

```bash
# Chạy J-plan chuẩn trên CIFAR-10 (random n<=5 vòng/pha, 20 vòng, ClaudeSelector vs FedImp & FedAWA)
python J-plan/run_j_plan.py --dataset cifar10 --rounds 20

# Ablation so sánh chế độ reset: iid_init vs best_anchor vs none
python J-plan/run_j_plan.py --dataset cifar10 --rounds 20 --drift-reset-mode best_anchor
```
