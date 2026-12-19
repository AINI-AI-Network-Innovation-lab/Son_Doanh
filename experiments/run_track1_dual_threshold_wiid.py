"""Hướng 1 (Track 1): Kiến trúc Server hợp nhất với 2 ngưỡng (tau_llm + tau_flip) kèm Cổng Loss (Loss Gate).

Chạy thực nghiệm cho cả 2 kịch bản (đánh giá cuối cùng bằng Stratified 80/20 Client Mean Accuracy,
hỗ trợ song song 2 GPU trên Kaggle T4 x2 qua --workers auto):
  - Kịch bản 1 (mặc định 12 mẫu, dễ chỉnh 10..20): Chạy tĩnh tới hội tụ trên hạt giống mới (seed=2026).
  - Kịch bản 2 (mặc định 5 lần x 3..4 pha, dễ chỉnh 5..10 lần): Chạy động có 2 ngưỡng + Cổng Loss:
      + Ngưỡng 1 (tau_llm): L-NCA + Manhattan (L1) quyết định gọi LLM đổi thuật toán.
      + Ngưỡng 2 (tau_flip) + Cổng Loss: Chạy 1 lượt forward không đạo hàm trên tập TRAIN cục bộ
        của client (0 rò rỉ tập val) để so sánh Loss(w_global) vs Loss(w_iid); chỉ phát w_iid cho
        100% client khi Loss(w_global) > Loss(w_iid) + margin, ngược lại giữ w_global học tiếp.
  - Đầu ra tự động vẽ biểu đồ Drift-Gated + Loss Gate cho từng Trial và bảng tổng hợp vào <out-dir>/plots/.

Ví dụ chạy nhanh (Kaggle T4 x2):
  python experiments/run_track1_dual_threshold_wiid.py --mode self-check --workers auto
  python experiments/run_track1_dual_threshold_wiid.py --mode scenario1 --num-random-combos 12 --workers auto
  python experiments/run_track1_dual_threshold_wiid.py --mode scenario2 --num-trials 5 --phases-per-trial 4 --loss-gate --workers auto
"""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_llm_two_scenarios import run_cli

if __name__ == "__main__":
    run_cli(default_track=1)
