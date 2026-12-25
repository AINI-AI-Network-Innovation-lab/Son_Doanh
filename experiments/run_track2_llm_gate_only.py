"""Hướng 2 (Track 2): Kiến trúc Server thực tế bỏ w_iid, chỉ giữ 1 ngưỡng quyết định gọi LLM (tau_llm).

Chạy thực nghiệm cho cả 2 kịch bản (đánh giá bằng Stratified 80/20 Client Mean Accuracy):
  - Kịch bản 1 (mặc định 12 mẫu, dễ chỉnh 10..20): Đo độ chính xác hội tụ của thuật toán LLM chọn
    đối đầu trực tiếp với FedAvg, MOON và 11 thuật toán T1..T6 còn lại trên cùng bộ dữ liệu A và w_0.
  - Kịch bản 2 (mặc định 5 lần x 3 pha, dễ chỉnh 5..10 lần x 3..4 pha): Chỉ dùng Ngưỡng 1 (L-NCA + L1)
    quyết định gọi LLM đổi thuật toán (luôn giữ w_global học tiếp), ghi nhận Stratified Client Mean Accuracy
    ngay trước mỗi thời điểm đổi pha và lấy trung bình qua 3..4 pha.

Ví dụ chạy nhanh:
  python experiments/run_track2_llm_gate_only.py --mode self-check
  python experiments/run_track2_llm_gate_only.py --mode scenario1 --num-random-combos 12
  python experiments/run_track2_llm_gate_only.py --mode scenario2 --num-trials 5 --phases-per-trial 4
"""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_llm_two_scenarios import run_cli

if __name__ == "__main__":
    run_cli(default_track=2)
