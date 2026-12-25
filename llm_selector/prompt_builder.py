"""Prompt-phase builder and JSON output validator for privacy-safe client signals -> 12-algorithm FL selection.

Architecture:
  - LLM Input Features: ONLY privacy-safe, model-free (`t = 0`) client data signals (`X_signals` `[D_sig x K]`
    and cross-client `X_summary`, plus `signal_names` and `num_clients`). Zero raw `client_label_counts`,
    zero privacy-leaking `Y3`, zero noisy random-`w_0` `Y4/Y6`, and zero post-upload server model signals.
  - LLM Candidate Space & Target Label: ALL 12 aggregation algorithms (`1..12` in `ALL12_CATALOG` across
    `T1..T6`), with mechanism descriptions and Non-IID suitability guides, paired with the 12-dimensional
    converged mean accuracy vector `A_mean = [A_1, ..., A_12]`.

Retains backward-compatible helpers (`format_example_ya`, `query_Y` arguments) for legacy callers.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from typing import Any

import numpy as np

from llm_selector.algo_catalog import (
    ALGO_CATALOG,
    ALL12_CATALOG,
    REPO_ROOT,
    AlgoEntry,
    get_algo_index_map,
)
from llm_selector.lnca_retriever import get_or_fit_lnca_retriever

# Forbidden dataset-partition & transform identifiers that MUST NEVER appear in zero-leakage prompts.
FORBIDDEN_LEAKAGE_TOKENS: tuple[str, ...] = (
    "balanced_iid",
    "inner_dirichlet",
    "classwise_dirichlet",
    "pathological_k2",
    "majority_skew",
    "rare_class_isolated",
    "log_normal_quantity",
    "coupled_qty_label",
    "fds_embedding",
    "dirichlet_sinkhorn",
    "left_tail_overfit",
    "gaussian_noise_graded",
    "rotation_clusters",
    "brightness_contrast_shift",
    "heterogeneous_label_noise",
)

# Strictly neutral mathematical & statistical definitions of the 15 t=0 client signals
# (zero partitioner names, zero transform names, zero hand-coded algorithm mapping hints).
SIGNAL_NEUTRAL_GUIDE_VI: dict[str, str] = {
    "log_n_eff": "Quy mo mau hieu dung sau khu trung lap: ln(1 + n_eff) / ln(5001) (so cang nho chung to may co it mau huan luyen).",
    "r_dup": "Ty le mau trung lap cam nhan theo ma bam MeanHash 8x8 trong [0, 1].",
    "S_entropy": "Entropy Shannon chuan hoa cua phan phoi nhan cuc bo trong [0, 1] (0 = tap trung 1 lop, 1 = deu tren tat ca C lop).",
    "HD_uniform": "Khoang cach Hellinger giua phan phoi nhan cuc bo va phan phoi deu 1/C trong [0, 1].",
    "m_missing_tau5": "Ty le lop co so mau nho hon 5 tren tong so C lop trong [0, 1].",
    "log_IR_capped": "Ty so mat can bang giua lop lon nhat va lop nho nhat theo thang log da chan tran trong [0, 1].",
    "label_peer_align": "Tuong dong cosine trung binh giua phac thao truc giao ngau nhien (Haar) cua phan phoi nhan may nay voi cac may khac trong [-1, 1].",
    "mu_luminance": "Do sang trung binh cua anh dau vao cuc bo tren thang [0, 1].",
    "sigma_contrast": "Do lech chuan do tuong phan anh dau vao cuc bo.",
    "r_clip_sat": "Ty le diem anh cham bien bao hoa <= 0.01 hoac >= 0.99 trong [0, 1].",
    "r_hf_noise": "Ty le nang luong thanh phan tan so cao (hieu giua anh goc va anh lam muot) tren phuong sai anh.",
    "edge_anisotropy": "Do bat dang huong gradient canh theo hai truc ngang va doc: (E_x - E_y) / (E_x + E_y) trong [-1, 1].",
    "vendi_diversity": "Chi so da dang pho tri rieng Vendi tren khong gian dac trung khong gian-mau 20 chieu trong [0, 1].",
    "feat_mmd_peer": "Khoang cach MMD trung binh giua phac thao dac trung DP-RFF 32 chieu cua may nay voi cac may khac.",
    "r_knn_disagree": "Ty le mau ma nhan goc khac voi nhan da so cua 5 lang gieng dac trung gan nhat cuc bo trong [0, 1].",
}

# Concise Non-IID data-heterogeneity suitability guide for all 12 candidate algorithms (T1..T6).
ALGO_HETEROGENEITY_GUIDE_VI: dict[int, str] = {
    1: (
        "Phù hợp khi lệch phân phối nhãn cục bộ vừa phải đi kèm chênh lệch cỡ mẫu (coupled_qty_label, "
        "log_normal_quantity); giảm hiệu lực khi mọi client đều thiếu nhiều lớp như nhau hoặc nhiễu miền ảnh/nhãn."
    ),
    2: (
        "Hội tụ ổn định, đạt trung bình cao trên đa số kịch bản lệch nhãn Dirichlet (inner_dirichlet, "
        "classwise_dirichlet, dirichlet_sinkhorn) nhờ thưởng mũ theo entropy nhãn kết hợp cỡ mẫu; cần thận trọng "
        "khi nhiễu nhãn (r_knn_disagree cao) tạo entropy giả cao."
    ),
    3: (
        "Bảo vệ các lớp thiểu số bị cô lập tại ít máy (rare_class_isolated); dễ bị nhiễu nếu tồn tại các client "
        "cỡ mẫu đuôi cực nhỏ (left_tail_overfit, log_n_eff thấp) hoặc nhiễu nhãn cục bộ."
    ),
    4: (
        "Điều tiết trọng số mượt theo bất đồng JSD-Hellinger, ổn định trên dữ liệu cân bằng IID, lệch sáng/tương phản "
        "(brightness_contrast_shift) hoặc nhiễu ảnh nhẹ."
    ),
    5: (
        "Khử ngoại lai hai đầu theo phân bố loss huấn luyện cục bộ (Mean/Median + phạt mũ); rất mạnh khi xuất hiện "
        "client nhiễu nhãn (heterogeneous_label_noise, r_knn_disagree cao) hoặc client đuôi cực nhỏ quá khớp nhanh "
        "(left_tail_overfit)."
    ),
    6: (
        "Tích lũy bình phương chuẩn gradient kết hợp tỷ phần mẫu qua Softmax; vững vàng dưới nhiễu ảnh Gaussian phân bậc "
        "(gaussian_noise_graded, r_hf_noise cao) và lệch cụm đặc trưng ngầm (fds_embedding)."
    ),
    7: (
        "[Hình học cập nhật tại server sau SGD cục bộ — không cần client gửi thêm tín hiệu] Giải Frank-Wolfe chuẩn "
        "nhỏ nhất trên động lượng độ dời để triệt tiêu xung đột hướng gradient giữa các cụm xoay ảnh (rotation_clusters) "
        "hoặc phân mảnh lớp cực đoan."
    ),
    8: (
        "[Hình học vector cập nhật tại server sau SGD cục bộ — không cần client gửi thêm tín hiệu] Tối ưu Adam + điều "
        "chuẩn góc cosine trên khoảng cách cập nhật ||tau_k - tau_g||_2; thích ứng rất mạnh dưới lệch miền ảnh "
        "(rotation_clusters, brightness_contrast_shift), lệch nhãn hỗn hợp và nhiễu cục bộ."
    ),
    9: (
        "[Tối ưu đa mục tiêu Pareto tại server sau SGD cục bộ — không cần client gửi thêm tín hiệu] Chuẩn hóa đơn vị "
        "pseudo-gradient để đảm bảo công bằng Pareto khi cỡ mẫu đồng đều; hội tụ chậm hơn khi cỡ mẫu hoặc nhãn lệch gắt."
    ),
    10: (
        "[Đám mây tham số tại server sau SGD cục bộ — không cần client gửi thêm tín hiệu] Gộp theo nghịch đảo khoảng "
        "cách L1 tới tâm đám mây tham số kết hợp cỡ mẫu; lọc tốt client lệch biên dưới dữ liệu IID hoặc nhiễu ảnh nhẹ, "
        "nhưng kém hiệu quả khi các client chia nhỏ lớp rời rạc."
    ),
    11: (
        "[Phân kỳ tham số tại server sau SGD cục bộ — không cần client gửi thêm tín hiệu] Ưu tiên top client phân kỳ L2 "
        "lớn để gom thông tin mới trên dữ liệu sạch cân bằng; dễ bị kéo lệch nếu có client đuôi nhỏ hoặc nhiễu nhãn."
    ),
    12: (
        "[Hình học lớp phân loại cuối tại server sau SGD cục bộ — không cần client gửi thêm tín hiệu] Đo đóng góp "
        "Shapley theo lớp qua cosine từng hàng trọng số lớp cuối (làm mượt EMA); xử lý xuất sắc lệch nhãn nặng "
        "(inner_dirichlet, pathological_k2, majority_skew, rare_class_isolated) mà không cần client tiết lộ đếm nhãn."
    ),
}

# Brief Vietnamese semantic descriptions of known privacy-safe t=0 client signals for the System Prompt.
SIGNAL_SEMANTIC_GUIDE_VI: dict[str, str] = {
    "log_n_eff": "Quy mô cỡ mẫu hiệu dụng sau khử trùng lặp cảm quan ln(1 + n_eff) chuẩn hóa trong [0, 1] (nhánh 1A).",
    "n_eff_share": "Tỷ phần cỡ mẫu hiệu dụng tương đối n_eff_k / sum_j n_eff_j giữa K client (nhánh 1A).",
    "r_dup": "Tỷ lệ ảnh trùng lặp/gần trùng lặp cảm quan 1 - n_unique / n_k trong [0, 1] (nhánh 1A).",
    "S_entropy": "Entropy Shannon chuẩn hóa của phân phối nhãn cục bộ trong [0, 1], bất biến hoán vị lớp (nhánh 1B).",
    "HD_uniform": "Khoảng cách Hellinger từ phân phối nhãn cục bộ tới phân phối đều 1/C trong [0, 1] (nhánh 1B).",
    "m_missing_tau5": "Tỷ lệ lớp khuyết có ngưỡng bảo vệ riêng tư (n_{k,c} < 5) trên tổng C lớp (nhánh 1B).",
    "log_IR_capped": "Log tỷ số mất cân bằng giữa lớp đông nhất và lớp có >= 5 mẫu, cắt trần chuẩn hóa [0, 1] (nhánh 1B).",
    "label_peer_align": (
        "Độ tương đồng góc trung bình giữa các client trên phác thảo trực giao ngẫu nhiên ẩn danh Q(q_k - u) "
        "trong [-1, 1]: dương cao khi đa số client dồn chung lớp (majority_skew), âm ở client giữ lớp hiếm cô lập (nhánh 1B)."
    ),
    "mu_luminance": "Độ sáng pixel trung bình của miền ảnh cục bộ trong [0, 1] (nhánh 1C).",
    "sigma_contrast": "Độ tương phản (độ lệch chuẩn cường độ pixel) cục bộ (nhánh 1C).",
    "r_clip_sat": "Tỷ lệ điểm ảnh chạm biên bão hòa (<= 0.01 hoặc >= 0.99), bắt hiện tượng dịch sáng/tương phản bị cắt biên (nhánh 1C).",
    "r_hf_noise": "Tỷ số năng lượng gradient không gian cao tần trên phương sai ảnh, tăng vọt khi ảnh bị nhiễu Gaussian (nhánh 1C).",
    "edge_anisotropy": "Độ bất đẳng hướng cạnh ngang-dọc (E[dx^2] - E[dy^2]) / (E[dx^2] + E[dy^2]), đổi dấu khi ảnh xoay 90°/270° (nhánh 1C).",
    "vendi_diversity": "Điểm đa dạng phổ đặc trưng Vendi chuẩn hóa trong [0, 1], giảm khi client gom cụm ngữ nghĩa hẹp (fds_embedding) (nhánh 1C).",
    "feat_mmd_peer": "Khoảng cách MMD trung bình liên client trên phác thảo DP-RFF chia 2x2 góc phần tư (||psi_k||_2 <= 1), bắt cả 4 góc xoay 0°/90°/180°/270° và lệch miền ảnh (nhánh 1C).",
    "r_knn_disagree": "Tỷ lệ bất đồng nhãn láng giềng gần k-NN (k=5) trên đặc trưng ảnh tại t=0, vọt cao khi nhãn bị lật nhiễu (heterogeneous_label_noise) dù entropy nhãn có vẻ đều (nhánh 1D).",
    "fisher_log_ratio": "Log tỷ số phân tán giữa các lớp trên nội lớp trong không gian đặc trưng ảnh tại t=0 (nhánh 1D).",
}


def _round_nested(values: list[list[float]], digits: int = 4) -> list[list[float]]:
    return [[round(float(x), digits) for x in row] for row in values]


def _compute_summary_from_matrix(
    x_signals: list[list[float]],
    signal_names: list[str],
    digits: int = 4,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name, row in zip(signal_names, x_signals):
        arr = np.asarray(row, dtype=np.float64)
        out[str(name)] = {
            "mean": round(float(np.mean(arr)), digits),
            "std": round(float(np.std(arr, ddof=0)), digits),
            "min": round(float(np.min(arr)), digits),
            "max": round(float(np.max(arr)), digits),
        }
    return out


def _sample_signals(sample: dict[str, Any]) -> list[list[float]]:
    if "data_signals" in sample:
        return sample["data_signals"]
    return sample["X_signals"]


def _sample_summary(sample: dict[str, Any]) -> dict[str, dict[str, float]] | None:
    if "data_signals_summary" in sample and isinstance(sample["data_signals_summary"], dict):
        return sample["data_signals_summary"]
    if "X_summary" in sample and isinstance(sample["X_summary"], dict):
        return sample["X_summary"]
    return None


def _sample_accuracy_mean(sample: dict[str, Any]) -> list[float]:
    if "accuracy_mean" in sample:
        return sample["accuracy_mean"]
    return sample["A_mean"]


def _sample_accuracy_per_client(sample: dict[str, Any]) -> list[list[float]] | None:
    if "accuracy_per_client" in sample:
        return sample["accuracy_per_client"]
    if "A_per_client" in sample:
        return sample["A_per_client"]
    return None


def resolve_default_dataset_path(
    explicit_path: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve the 550-sample 12-algorithm dataset path across local workspace, git repo, and Google Colab Drive."""
    if explicit_path is not None and str(explicit_path).strip():
        return pathlib.Path(explicit_path)

    candidates = [
        REPO_ROOT / "results" / "data_signal_and_accuracy_labels.jsonl",
        pathlib.Path("/content/drive/MyDrive/FL_Prep_All12_550/data_signal_and_accuracy_labels.jsonl"),
        pathlib.Path("/content/drive/MyDrive/FL_Prep_All12_550/llm_ClientSignals_All12_550.jsonl"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _summary_feature_vector_from_dict(
    x_summary: dict[str, dict[str, float]],
    signal_names: list[str],
) -> np.ndarray:
    vals: list[float] = []
    for s_name in signal_names:
        st = x_summary[s_name]
        vals.extend(
            [
                float(st["mean"]),
                float(st["std"]),
                float(st["min"]),
                float(st["max"]),
            ]
        )
    return np.asarray(vals, dtype=np.float64)


def select_reference_examples(
    examples_samples: list[dict[str, Any]],
    *,
    query_X: list[list[float]] | None = None,
    signal_names: list[str] | None = None,
    query_X_summary: dict[str, dict[str, float]] | None = None,
    retrieval_mode: str = "all",
    top_k: int = 60,
    exclude_sample_key: str | None = None,
    exclude_combo_id: int | None = None,
    exclude_partition_transform: tuple[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Filter reference `[X | A_mean(12)]` examples with strict holdout exclusion and `all`/`knn`/`stratified` retrieval."""
    filtered: list[dict[str, Any]] = []
    for s in examples_samples:
        if exclude_sample_key is not None and str(s.get("sample_key")) == str(exclude_sample_key):
            continue
        if (
            exclude_combo_id is not None
            and s.get("combo_id") is not None
            and int(s["combo_id"]) == int(exclude_combo_id)
        ):
            continue
        if exclude_partition_transform is not None:
            p_ex, t_ex = exclude_partition_transform
            if str(s.get("partition_name")) == str(p_ex) and str(s.get("transform_name")) == str(t_ex):
                continue
        filtered.append(s)

    if not filtered:
        return []

    mode = str(retrieval_mode).strip().lower()
    if mode == "all":
        return filtered

    k_cap = max(1, int(top_k))
    if k_cap >= len(filtered) and mode != "knn":
        return filtered

    if mode == "stratified":
        by_combo: dict[Any, list[dict[str, Any]]] = {}
        for idx, s in enumerate(filtered):
            key = s.get("combo_id", (s.get("partition_name"), s.get("transform_name"), idx))
            by_combo.setdefault(key, []).append(s)
        selected: list[dict[str, Any]] = []
        round_idx = 0
        combo_keys = sorted(by_combo.keys(), key=lambda x: str(x))
        while len(selected) < min(k_cap, len(filtered)):
            added = False
            for ck in combo_keys:
                bucket = by_combo[ck]
                if round_idx < len(bucket):
                    selected.append(bucket[round_idx])
                    added = True
                    if len(selected) >= k_cap:
                        break
            if not added:
                break
            round_idx += 1
        return selected

    mode = str(retrieval_mode).strip().lower()
    if mode in ("lnca_l1", "lnca_l2", "lnca_acc_l1", "lnca_acc_l2"):
        refs, _, _ = select_reference_examples_with_meta(
            examples_samples=examples_samples,
            query_X=query_X,
            signal_names=signal_names,
            query_X_summary=query_X_summary,
            retrieval_mode=mode,
            top_k=top_k,
            exclude_sample_key=exclude_sample_key,
            exclude_combo_id=exclude_combo_id,
            exclude_partition_transform=exclude_partition_transform,
        )
        return refs

    if mode != "knn":
        raise ValueError(
            f"Unsupported retrieval_mode='{retrieval_mode}', expected 'all', 'knn', 'stratified', "
            "'lnca_l1', 'lnca_l2', 'lnca_acc_l1', or 'lnca_acc_l2'"
        )

    sig_list = (
        [str(x) for x in signal_names]
        if signal_names is not None
        else [str(x) for x in filtered[0].get("signal_names", [])]
    )
    if not sig_list:
        return filtered[:k_cap]

    if query_X_summary is not None:
        q_sum = query_X_summary
    elif query_X is not None:
        q_sum = _compute_summary_from_matrix(query_X, sig_list, digits=6)
    else:
        raise ValueError("retrieval_mode='knn' requires query_X_summary or query_X")

    ref_vecs: list[np.ndarray] = []
    for s in filtered:
        s_sum_existing = _sample_summary(s)
        if s_sum_existing is not None:
            ref_vecs.append(_summary_feature_vector_from_dict(s_sum_existing, sig_list))
        else:
            s_sum = _compute_summary_from_matrix(_sample_signals(s), sig_list, digits=6)
            ref_vecs.append(_summary_feature_vector_from_dict(s_sum, sig_list))

    mat = np.vstack(ref_vecs)
    q_vec = _summary_feature_vector_from_dict(q_sum, sig_list)
    mu = np.mean(mat, axis=0)
    sd = np.maximum(np.std(mat, axis=0, ddof=0), 1e-6)
    z_mat = (mat - mu) / sd
    z_q = (q_vec - mu) / sd
    dists = np.linalg.norm(z_mat - z_q[None, :], axis=1)
    nearest_order = np.argsort(dists, kind="mergesort")[: min(k_cap, len(filtered))]
    return [filtered[int(i)] for i in nearest_order]


def _compact_summary_rows(
    sample: dict[str, Any],
    signal_names: list[str],
    digits: int = 4,
) -> list[list[float]]:
    """Return `[D_sig x 4]` matrix `[[mean, std, min, max], ...]` aligned with `signal_names`."""
    x_sum = _sample_summary(sample)
    if x_sum is not None:
        rows: list[list[float]] = []
        for s_name in signal_names:
            st = x_sum[s_name]
            rows.append(
                [
                    round(float(st["mean"]), digits),
                    round(float(st["std"]), digits),
                    round(float(st["min"]), digits),
                    round(float(st["max"]), digits),
                ]
            )
        return rows
    x_mat = _sample_signals(sample)
    computed = _compute_summary_from_matrix(x_mat, signal_names, digits=digits)
    return [
        [
            computed[s_name]["mean"],
            computed[s_name]["std"],
            computed[s_name]["min"],
            computed[s_name]["max"],
        ]
        for s_name in signal_names
    ]


def format_example_xa(
    sample: dict[str, Any],
    signal_names: list[str] | None = None,
    round_digits: int = 4,
    signal_repr: str = "summary",
    include_per_client_a: bool = False,
) -> dict[str, Any]:
    """Compact privacy-safe `[X | accuracy_mean(12)]` example record for System Prompt in-context learning.

    `signal_repr`:
      - `"summary"`: embeds `X_stat` (`[D_sig x 4]` rows of `[mean, std, min, max]` across K clients)
      - `"matrix"`: embeds full `X` (`[D_sig x K]` per-client privacy-safe signals)
      - `"both"`: embeds both `X_stat` and `X`
    """
    names = list(signal_names) if signal_names is not None else list(sample.get("signal_names", []))
    a_vec = [round(float(a), round_digits) for a in _sample_accuracy_mean(sample)]
    ranked = sample.get("top3_algo_ids")
    if not ranked:
        order = sorted(range(len(a_vec)), key=lambda i: (-a_vec[i], i))
        ranked = [i + 1 for i in order[:3]]

    item: dict[str, Any] = {}
    if signal_repr in ("summary", "both"):
        item["X_stat"] = _compact_summary_rows(sample, names, digits=round_digits)
    if signal_repr in ("matrix", "both"):
        item["X"] = _round_nested(_sample_signals(sample), digits=round_digits)
    if signal_repr not in ("summary", "matrix", "both"):
        raise ValueError(f"Unsupported signal_repr='{signal_repr}', expected 'summary', 'matrix', or 'both'")

    item["A"] = a_vec
    item["best_algo_id"] = int(sample["best_algo_id"])
    item["top3_algo_ids"] = [int(x) for x in ranked[:3]]
    per_client_a = _sample_accuracy_per_client(sample)
    if include_per_client_a and per_client_a is not None:
        item["A_per_client"] = _round_nested(per_client_a, digits=round_digits)
    return item


def format_example_ya(
    sample: dict[str, Any],
    round_digits: int = 4,
    include_per_client_a: bool = False,
) -> dict[str, Any]:
    """Legacy `[Y | A]` formatter (delegates to `format_example_xa` when sample contains `data_signals` or `X_signals`)."""
    if ("data_signals" in sample or "X_signals" in sample) and "Y" not in sample:
        return format_example_xa(
            sample,
            round_digits=round_digits,
            signal_repr="matrix",
            include_per_client_a=include_per_client_a,
        )
    item: dict[str, Any] = {
        "Y": _round_nested(sample["Y"], digits=round_digits),
        "A": [round(float(a), round_digits) for a in _sample_accuracy_mean(sample)],
        "best_algo_id": int(sample["best_algo_id"]),
    }
    if "client_num_examples" in sample:
        item["n"] = [int(x) for x in sample["client_num_examples"]]
    per_client_a = _sample_accuracy_per_client(sample)
    if include_per_client_a and per_client_a is not None:
        item["A_per_client"] = _round_nested(per_client_a, digits=round_digits)
    return item


def build_client_signals_system_prompt(
    examples_samples: list[dict[str, Any]],
    signal_names: list[str] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    signal_repr: str = "summary",
    include_per_client_a: bool = False,
    include_predicted_scores: bool = False,
) -> str:
    """Build System Prompt mapping privacy-safe `t = 0` client signals `X` -> best of 12 FL algorithms (`T1..T6`)."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    m_algos = len(algos)

    if signal_names is not None:
        sig_list = [str(s) for s in signal_names]
    elif examples_samples and "signal_names" in examples_samples[0]:
        sig_list = [str(s) for s in examples_samples[0]["signal_names"]]
    else:
        sig_list = list(SIGNAL_SEMANTIC_GUIDE_VI.keys())[:15]
    d_sig = len(sig_list)

    sig_lines: list[str] = []
    for idx, s_name in enumerate(sig_list, start=1):
        desc = SIGNAL_SEMANTIC_GUIDE_VI.get(
            s_name, "Tín hiệu thống kê dữ liệu cục bộ đảm bảo riêng tư tại t = 0."
        )
        sig_lines.append(f"  {idx:2d}. `{s_name}` (hàng chỉ số {idx - 1}): {desc}")
    signals_block = "\n".join(sig_lines)

    algo_lines: list[str] = []
    for e in algos:
        het_guide = ALGO_HETEROGENEITY_GUIDE_VI.get(e.algo_id, "")
        branch_note = (
            "Nhánh T1–T3 (tổng hợp có xét đại lượng thống kê/loss/gradient cục bộ trong vòng FL)"
            if e.algo_id <= 6
            else "Nhánh T4–T6 (tổng hợp dựa trên hình học trọng số/độ dời tại server sau SGD cục bộ, KHÔNG yêu cầu client gửi thêm tín hiệu đầu vào)"
        )
        line = (
            f"- Chỉ số {e.algo_id}: {e.name} [{e.paper_ref}] — {e.group} ({branch_note})\n"
            f"  + Cơ chế tổng hợp: {e.mechanism_desc_vi}"
        )
        if het_guide:
            line += f"\n  + Đặc tính chịu lệch dữ liệu Non-IID: {het_guide}"
        algo_lines.append(line)
    algo_block = "\n".join(algo_lines)

    formatted_examples = [
        json.dumps(
            format_example_xa(
                s,
                signal_names=sig_list,
                round_digits=round_digits,
                signal_repr=signal_repr,
                include_per_client_a=include_per_client_a,
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for s in examples_samples
    ]
    examples_block = "\n".join(formatted_examples) if formatted_examples else "(Chưa nạp mẫu [X | A])"

    input_schema = {
        "num_clients": "Số nguyên dương K — tổng số client tham gia huấn luyện liên kết.",
        "algo_index_map": f"Từ điển ánh xạ chỉ số chuỗi '1'..'{m_algos}' sang tên chính xác của {m_algos} thuật toán.",
        "signal_names": f"Danh sách {d_sig} tên tín hiệu dữ liệu cục bộ đảm bảo riêng tư (theo đúng thứ tự hàng 0..{d_sig - 1}).",
        "X_summary": (
            f"Từ điển tóm tắt phân bố liên client {{signal_name: {{'mean', 'std', 'min', 'max'}}}} trên K client "
            "cho từng tín hiệu."
        ),
        "X_signals": (
            f"Ma trận số thực kích thước {d_sig} x K trích xuất tại t = 0 (trước huấn luyện, không chứa bảng đếm nhãn "
            "client_label_counts, không lộ tên lớp, không phụ thuộc mô hình khởi tạo ngẫu nhiên w_0)."
        ),
    }
    output_schema: dict[str, str] = {
        "selected_algo_id": f"Số nguyên duy nhất trong đoạn [1, {m_algos}] chỉ định thuật toán tổng hợp tối ưu được chọn.",
        "selected_algo_name": "Chuỗi tên chính xác của thuật toán khớp với selected_algo_id trong algo_index_map.",
    }
    if include_predicted_scores:
        output_schema["predicted_scores"] = (
            f"Danh sách {m_algos} số thực ước lượng độ chính xác trung bình kỳ vọng [A_1, ..., A_{m_algos}] "
            "tương ứng với các thuật toán 1..12."
        )
        example_out = (
            '{"selected_algo_id": 8, "selected_algo_name": "FedAWA", '
            '"predicted_scores": [0.641, 0.652, 0.512, 0.638, 0.649, 0.644, 0.635, 0.671, 0.418, 0.523, 0.509, 0.664]}'
        )
    else:
        example_out = '{"selected_algo_id": 12, "selected_algo_name": "ShapFed-WA"}'

    if signal_repr == "summary":
        repr_legend = (
            f"- `X_stat`: Ma trận tóm tắt kích thước {d_sig} x 4 theo đúng thứ tự `signal_names`; "
            "hàng thứ i là `[mean, std, min, max]` qua K client của tín hiệu thứ i."
        )
    elif signal_repr == "matrix":
        repr_legend = (
            f"- `X`: Ma trận tín hiệu riêng tư kích thước {d_sig} x K theo đúng thứ tự `signal_names`; "
            "hàng thứ i là vector giá trị của K client trên tín hiệu thứ i."
        )
    else:
        repr_legend = (
            f"- `X_stat`: Ma trận tóm tắt {d_sig} x 4 (`[mean, std, min, max]` qua K client) và "
            f"`X`: Ma trận đầy đủ {d_sig} x K theo thứ tự `signal_names`."
        )

    return (
        "# 1. VAI TRÒ, KIẾN TRÚC BẢO ĐẢM RIÊNG TƯ VÀ NHIỆM VỤ\n"
        "- Vai trò: Bạn là bộ điều phối lựa chọn thuật toán tổng hợp mô hình toàn cục (Global Aggregation Selector) "
        "cho hệ thống Học liên kết (Federated Learning) dưới dữ liệu Non-IID phức hợp.\n"
        "- Nguyên tắc tách bạch Đầu vào và Không gian lựa chọn:\n"
        f"  + Đầu vào quan sát (`X_signals` / `X_summary`): CHỈ gồm {d_sig} tín hiệu đặc trưng dữ liệu cục bộ đảm bảo "
        "tính riêng tư trích xuất tại `t = 0` (bất biến tuyệt đối với hoán vị tên lớp, không gửi `client_label_counts`, "
        "không dùng tín hiệu nhiễu trên trọng số ngẫu nhiên `w_0`, và không yêu cầu chạy thử mô hình).\n"
        f"  + Không gian ứng viên lựa chọn (`1..{m_algos}`): Bao gồm TRỌN BỘ {m_algos} thuật toán tổng hợp thuộc cả "
        "6 nhóm `T1..T6` (`1..6`: FedDisco, FedImp, FedLA, FedGBE, FedA2W, FedAAW; `7..12`: FedAWARE, FedAWA, "
        "FedMGDA+, RegSimAgg, FedCW, ShapFed-WA). Các thuật toán `T4–T6` tính hình học trọng số/cập nhật trực tiếp "
        "tại server sau khi client chạy SGD cục bộ nên không cần thêm tín hiệu đầu vào từ client, nhưng hoàn toàn nằm "
        "trong tập ứng viên để bạn chọn khi cấu trúc bất đồng nhất dữ liệu phù hợp với cơ chế của chúng.\n"
        "- Nhiệm vụ: Phân tích bức tranh bất đồng nhất dữ liệu từ `X_signals` và `X_summary` để chọn ra ĐÚNG 1 thuật toán "
        f"trong `{1}..{m_algos}` giúp mô hình toàn cục đạt độ chính xác kiểm định trung bình (`A_mean`) cao nhất trên toàn bộ K client.\n\n"
        f"# 2. BỘ {d_sig} TÍN HIỆU DỮ LIỆU CỤC BỘ ĐẢM BẢO RIÊNG TƯ (THỨ TỰ HÀNG TRONG X_signals)\n"
        f"{signals_block}\n\n"
        f"# 3. DANH MỤC {m_algos} THUẬT TOÁN TỔNG HỢP ỨNG VIÊN (T1..T6)\n"
        f"{algo_block}\n\n"
        "# 4. QUY TẮC CHẨN ĐOÁN DỮ LIỆU VÀ SUY LUẬN\n"
        "1. Chẩn đoán đồng thời 4 trục bất đồng nhất từ `X_summary` và `X_signals`:\n"
        "   - Trục quy mô & đuôi nhỏ (1A: `log_n_eff`, `r_dup`): phát hiện client cực nhỏ dễ quá khớp (`left_tail_overfit`) "
        "hoặc lệch cỡ mẫu log-normal để tránh các thuật toán phóng đại trọng số máy nhỏ.\n"
        "   - Trục hình thái nhãn ẩn danh & cấu trúc liên máy (1B: `S_entropy`, `HD_uniform`, `m_missing_tau5`, `log_IR_capped`, "
        "`label_peer_align`): phân biệt lệch nhãn Dirichlet với khuyết lớp cứng (`pathological_k2`), đa số dồn chung lớp "
        "(`majority_skew`, `label_peer_align` dương cao) hoặc lớp hiếm cô lập (`rare_class_isolated`).\n"
        "   - Trục lệch miền ảnh & hình học không gian (1C: `mu_luminance`, `sigma_contrast`, `r_clip_sat`, `r_hf_noise`, "
        "`edge_anisotropy`, `vendi_diversity`, `feat_mmd_peer`): phát hiện nhiễu ảnh Gaussian (`r_hf_noise` cao), dịch sáng/cắt "
        "biên (`r_clip_sat` cao), cụm xoay góc 0°/90°/180°/270° (`edge_anisotropy` đổi dấu kèm `feat_mmd_peer` cao), hoặc cụm ngữ nghĩa hẹp.\n"
        "   - Trục mâu thuẫn nhãn - đặc trưng (1D: `r_knn_disagree`): phát hiện nhiễu lật nhãn cục bộ (`heterogeneous_label_noise`) "
        "ngay cả khi `S_entropy` cao giống dữ liệu IID sạch.\n"
        f"2. Đối chiếu mẫu truy vấn với cơ chế của {m_algos} thuật toán ở Phần 3 và tập kết quả thực nghiệm `[X | A]` "
        f"(trong đó `A = [A_1, ..., A_{m_algos}]` là độ chính xác hội tụ thực tế của cả {m_algos} thuật toán) ở Phần 5 để chọn thuật toán tối ưu.\n"
        "3. Đầu ra bắt buộc là DUY NHẤT 1 đối tượng JSON hợp lệ khớp định nghĩa ở Phần 6.2, không kèm bất kỳ giải thích văn bản nào ngoài JSON.\n\n"
        f"# 5. TẬP DỮ LIỆU THỰC NGHIỆM THAM CHIẾU ({len(examples_samples)} MẪU [X | A_mean({m_algos})])\n"
        "Chú thích các trường trong mỗi mẫu JSON bên dưới:\n"
        f"{repr_legend}\n"
        f"- `A`: Vector {m_algos} số thực `[A_1, ..., A_{m_algos}]` biểu thị độ chính xác kiểm định trung bình trên K client "
        f"của lần lượt {m_algos} thuật toán `1..{m_algos}` sau hội tụ (dừng sớm patience = 5).\n"
        f"- `best_algo_id`: Chỉ số thuật toán (`1..{m_algos}`) đạt độ chính xác trung bình cao nhất trong `A`.\n"
        "- `top3_algo_ids`: Ba chỉ số thuật toán đạt độ chính xác cao nhất theo thứ tự giảm dần.\n\n"
        "Danh sách mẫu thực nghiệm:\n"
        f"{examples_block}\n\n"
        "# 6. ĐỊNH NGHĨA CẤU TRÚC JSON ĐẦU VÀO VÀ ĐẦU RA\n"
        "## 6.1. Cấu trúc JSON đầu vào (User Context):\n"
        f"{json.dumps(input_schema, ensure_ascii=False, indent=2)}\n\n"
        "## 6.2. Cấu trúc JSON đầu ra duy nhất (bắt buộc):\n"
        f"{json.dumps(output_schema, ensure_ascii=False, indent=2)}\n"
        f"Ví dụ định dạng trả về hợp lệ: {example_out}\n"
    )


def build_client_signals_context_payload(
    query_X: list[list[float]],
    signal_names: list[str],
    query_X_summary: dict[str, dict[str, float]] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
) -> dict[str, Any]:
    """Build privacy-safe User Context JSON containing `X_signals`, `X_summary`, and 12-algo `algo_index_map`."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    sig_list = [str(s) for s in signal_names]
    if not sig_list:
        raise ValueError("signal_names must be non-empty")
    if len(query_X) != len(sig_list):
        raise ValueError(
            f"query_X row count ({len(query_X)}) must match signal_names length ({len(sig_list)})"
        )
    k_clients = len(query_X[0]) if query_X else 0
    if k_clients <= 0:
        raise ValueError("query_X must have at least 1 client column")
    for r_idx, row in enumerate(query_X):
        if len(row) != k_clients:
            raise ValueError(f"Row {r_idx} of query_X has length {len(row)} != {k_clients}")
        for val in row:
            if not math.isfinite(float(val)):
                raise ValueError(f"Non-finite value in query_X row {r_idx} ('{sig_list[r_idx]}')")

    rounded_x = _round_nested(query_X, digits=round_digits)
    summary_obj = (
        query_X_summary
        if query_X_summary is not None
        else _compute_summary_from_matrix(query_X, sig_list, digits=round_digits)
    )
    return {
        "num_clients": int(k_clients),
        "algo_index_map": get_algo_index_map(algos),
        "signal_names": sig_list,
        "X_summary": summary_obj,
        "X_signals": rounded_x,
    }


def build_client_signals_prompt_bundle(
    examples_samples: list[dict[str, Any]],
    query_X: list[list[float]],
    signal_names: list[str],
    query_X_summary: dict[str, dict[str, float]] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    signal_repr: str = "summary",
    include_per_client_a: bool = False,
    include_predicted_scores: bool = False,
) -> dict[str, Any]:
    """Return `{'system_prompt', 'context', 'context_json_str', 'messages'}` for 12-algo LLM selection."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    sys_prompt = build_client_signals_system_prompt(
        examples_samples=examples_samples,
        signal_names=signal_names,
        entries=algos,
        round_digits=round_digits,
        signal_repr=signal_repr,
        include_per_client_a=include_per_client_a,
        include_predicted_scores=include_predicted_scores,
    )
    ctx_obj = build_client_signals_context_payload(
        query_X=query_X,
        signal_names=signal_names,
        query_X_summary=query_X_summary,
        entries=algos,
        round_digits=round_digits,
    )
    ctx_json_str = json.dumps(ctx_obj, ensure_ascii=False, indent=2)
    return {
        "system_prompt": sys_prompt,
        "context": ctx_obj,
        "context_json_str": ctx_json_str,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": ctx_json_str},
        ],
    }


# ---------------------------------------------------------------------------
# Unified / Backward-Compatible Entry Points (exported by `llm_selector.__init__`)
# ---------------------------------------------------------------------------


def build_system_prompt(
    examples_samples: list[dict[str, Any]],
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    include_per_client_a: bool = False,
    signal_names: list[str] | None = None,
    signal_repr: str = "summary",
    include_predicted_scores: bool = False,
) -> str:
    """Build System Prompt: uses privacy-safe 12-algo client-signal mode by default when `X_signals` is used."""
    use_new = (
        signal_names is not None
        or (examples_samples and ("data_signals" in examples_samples[0] or "X_signals" in examples_samples[0]))
        or (entries is not None and len(entries) == len(ALL12_CATALOG))
        or (not examples_samples and entries is None)
    )
    if use_new:
        return build_client_signals_system_prompt(
            examples_samples=examples_samples,
            signal_names=signal_names,
            entries=entries if entries is not None else ALL12_CATALOG,
            round_digits=round_digits,
            signal_repr=signal_repr,
            include_per_client_a=include_per_client_a,
            include_predicted_scores=include_predicted_scores,
        )

    # Legacy 6-algo Y=[Y1..Y6] fallback for backward compatibility
    algos = entries if entries is not None else ALGO_CATALOG
    m_algos = len(algos)
    algo_lines = [
        f"- Chỉ số {e.algo_id}: {e.name} [{e.paper_ref}] (Nhóm {e.group})\n"
        f"  + Tín hiệu hàng Y_{e.algo_id} ({e.signal_key}): {e.signal_desc_vi}\n"
        f"  + Cơ chế tổng hợp gốc: {e.mechanism_desc_vi}"
        for e in algos
    ]
    formatted_examples = [
        json.dumps(
            format_example_ya(s, round_digits=round_digits, include_per_client_a=include_per_client_a),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for s in examples_samples
    ]
    examples_block = "\n".join(formatted_examples) if formatted_examples else "(Chưa nạp mẫu [Y|A])"
    input_schema = {
        "num_clients": "Số nguyên dương k — tổng số client tham gia huấn luyện.",
        "algo_index_map": f"Từ điển ánh xạ chỉ số chuỗi '1'..'{m_algos}' sang tên thuật toán tương ứng.",
        "Y": f"Ma trận số thực kích thước {m_algos} x k.",
    }
    output_schema = {
        "selected_algo_id": f"Số nguyên duy nhất trong đoạn [1, {m_algos}].",
        "selected_algo_name": "Chuỗi tên chính xác của thuật toán tương ứng.",
    }
    return (
        "# 1. VAI TRÒ, PHẠM VI VÀ NHIỆM VỤ\n"
        f"Chọn 1 thuật toán trong {m_algos} thuật toán.\n\n"
        f"# 2. DANH MỤC {m_algos} THUẬT TOÁN\n" + "\n".join(algo_lines) + "\n\n"
        f"# 3. TẬP VÍ DỤ ({len(examples_samples)} MẪU)\n{examples_block}\n\n"
        f"# 4. CẤU TRÚC JSON\nĐầu vào:\n{json.dumps(input_schema, ensure_ascii=False, indent=2)}\n"
        f"Đầu ra:\n{json.dumps(output_schema, ensure_ascii=False, indent=2)}\n"
    )


def build_context_payload(
    query_Y: list[list[float]] | None = None,
    client_num_examples: list[int] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    *,
    query_X: list[list[float]] | None = None,
    signal_names: list[str] | None = None,
    query_X_summary: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Build Context JSON payload for `query_X` + `signal_names` (12-algo default) or legacy `query_Y`."""
    if query_X is not None or signal_names is not None:
        if query_X is None or signal_names is None:
            raise ValueError("Both query_X and signal_names must be provided for privacy-safe client signals")
        return build_client_signals_context_payload(
            query_X=query_X,
            signal_names=signal_names,
            query_X_summary=query_X_summary,
            entries=entries if entries is not None else ALL12_CATALOG,
            round_digits=round_digits,
        )

    if query_Y is None:
        raise ValueError("Must provide query_X + signal_names (recommended) or legacy query_Y")
    algos = entries if entries is not None else ALGO_CATALOG
    if len(query_Y) != len(algos):
        raise ValueError(
            f"query_Y must have {len(algos)} rows matching catalog entries, got {len(query_Y)}"
        )
    k_clients = len(query_Y[0]) if query_Y else 0
    for r_idx, row in enumerate(query_Y):
        if len(row) != k_clients:
            raise ValueError(f"Row {r_idx} of query_Y has length {len(row)} != {k_clients}")

    payload: dict[str, Any] = {
        "num_clients": int(k_clients),
        "algo_index_map": get_algo_index_map(algos),
    }
    if client_num_examples is not None:
        payload["client_num_examples"] = [int(x) for x in client_num_examples]
    payload["Y"] = _round_nested(query_Y, digits=round_digits)
    return payload


def build_prompt_bundle(
    examples_samples: list[dict[str, Any]],
    query_Y: list[list[float]] | None = None,
    client_num_examples: list[int] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    include_per_client_a: bool = False,
    *,
    query_X: list[list[float]] | None = None,
    signal_names: list[str] | None = None,
    query_X_summary: dict[str, dict[str, float]] | None = None,
    signal_repr: str = "summary",
    include_predicted_scores: bool = False,
) -> dict[str, Any]:
    """Return `{'system_prompt', 'context', 'context_json_str', 'messages'}` ready for any LLM API."""
    if query_X is not None or signal_names is not None:
        if query_X is None or signal_names is None:
            raise ValueError("Both query_X and signal_names must be provided")
        return build_client_signals_prompt_bundle(
            examples_samples=examples_samples,
            query_X=query_X,
            signal_names=signal_names,
            query_X_summary=query_X_summary,
            entries=entries if entries is not None else ALL12_CATALOG,
            round_digits=round_digits,
            signal_repr=signal_repr,
            include_per_client_a=include_per_client_a,
            include_predicted_scores=include_predicted_scores,
        )

    if query_Y is None:
        raise ValueError("Must provide query_X + signal_names or legacy query_Y")
    algos = entries if entries is not None else ALGO_CATALOG
    sys_prompt = build_system_prompt(
        examples_samples=examples_samples,
        entries=algos,
        round_digits=round_digits,
        include_per_client_a=include_per_client_a,
    )
    ctx_obj = build_context_payload(
        query_Y=query_Y,
        client_num_examples=client_num_examples,
        entries=algos,
        round_digits=round_digits,
    )
    ctx_json_str = json.dumps(ctx_obj, ensure_ascii=False, indent=2)
    return {
        "system_prompt": sys_prompt,
        "context": ctx_obj,
        "context_json_str": ctx_json_str,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": ctx_json_str},
        ],
    }


def parse_and_validate_llm_choice(
    raw_response: str,
    entries: list[AlgoEntry] | None = None,
    require_predicted_scores: bool = False,
) -> dict[str, Any]:
    """Parse and strictly validate LLM JSON output (`selected_algo_id` in `1..12`, `selected_algo_name`, optional `predicted_scores`)."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    id_to_name = {int(e.algo_id): e.name for e in algos}
    m_algos = len(algos)

    cleaned = raw_response.strip()
    fence_match = re.fullmatch(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM output must be a single JSON object")
    if "selected_algo_id" not in parsed or "selected_algo_name" not in parsed:
        raise KeyError("LLM JSON must contain 'selected_algo_id' and 'selected_algo_name'")

    algo_id = int(parsed["selected_algo_id"])
    if algo_id not in id_to_name:
        raise ValueError(f"selected_algo_id={algo_id} not in valid range {sorted(id_to_name)}")

    expected_name = id_to_name[algo_id]
    given_name = str(parsed["selected_algo_name"]).strip()
    if given_name.lower() != expected_name.lower():
        raise ValueError(
            f"selected_algo_name '{given_name}' does not match id {algo_id} ('{expected_name}')"
        )

    result: dict[str, Any] = {
        "selected_algo_id": algo_id,
        "selected_algo_name": expected_name,
    }

    if require_predicted_scores and "predicted_scores" not in parsed:
        raise KeyError("LLM JSON must contain 'predicted_scores' when require_predicted_scores=True")

    if "predicted_scores" in parsed and parsed["predicted_scores"] is not None:
        raw_scores = parsed["predicted_scores"]
        if isinstance(raw_scores, list):
            if len(raw_scores) != m_algos:
                raise ValueError(
                    f"predicted_scores list must have length {m_algos}, got {len(raw_scores)}"
                )
            scores_vec = [float(x) for x in raw_scores]
        elif isinstance(raw_scores, dict):
            scores_vec = []
            for e in algos:
                k_str = str(e.algo_id)
                if k_str in raw_scores:
                    scores_vec.append(float(raw_scores[k_str]))
                elif e.name in raw_scores:
                    scores_vec.append(float(raw_scores[e.name]))
                else:
                    raise KeyError(
                        f"predicted_scores dict missing key '{k_str}' (or '{e.name}')"
                    )
        else:
            raise ValueError("predicted_scores must be a list of floats or dict keyed by algo_id")

        if any(not math.isfinite(v) for v in scores_vec):
            raise ValueError("predicted_scores contains non-finite values")
        result["predicted_scores"] = [round(v, 6) for v in scores_vec]

    return result


def select_reference_examples_with_meta(
    examples_samples: list[dict[str, Any]],
    *,
    query_X: list[list[float]] | None = None,
    signal_names: list[str] | None = None,
    query_X_summary: dict[str, dict[str, float]] | None = None,
    retrieval_mode: str = "lnca_l1",
    top_k: int = 60,
    exclude_sample_key: str | None = None,
    exclude_combo_id: int | None = None,
    exclude_partition_transform: tuple[str, str] | None = None,
    exclude_partition_name: str | None = None,
    exclude_transform_name: str | None = None,
    lnca_rank: int = 16,
    lnca_seed: int = 42,
) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
    """Leak-free reference filtering + Tier-1/Tier-2 retrieval returning `(samples, distances, meta)`.

    Supports:
      - `lnca_l1`     : Low-Rank L-NCA (r=16, combo Soft-NN) + exact Manhattan L1 (recommended default)
      - `lnca_l2`     : Low-Rank L-NCA (r=16, combo Soft-NN) + exact Euclidean L2
      - `lnca_acc_l1` : Low-Rank L-NCA (r=16, 12-D accuracy_mean regression) + exact Manhattan L1
      - `lnca_acc_l2` : Low-Rank L-NCA (r=16, 12-D accuracy_mean regression) + exact Euclidean L2
      - `knn`         : Clamped Z-score (floor=0.01) + exact Euclidean L2
      - `all` / `stratified`
    """
    filtered: list[dict[str, Any]] = []
    for s in examples_samples:
        if exclude_sample_key is not None and str(s.get("sample_key")) == str(exclude_sample_key):
            continue
        if (
            exclude_combo_id is not None
            and s.get("combo_id") is not None
            and int(s["combo_id"]) == int(exclude_combo_id)
        ):
            continue
        if exclude_partition_transform is not None:
            p_ex, t_ex = exclude_partition_transform
            if str(s.get("partition_name")) == str(p_ex) and str(s.get("transform_name")) == str(t_ex):
                continue
        if exclude_partition_name is not None and str(s.get("partition_name")) == str(exclude_partition_name):
            continue
        if exclude_transform_name is not None and str(s.get("transform_name")) == str(exclude_transform_name):
            continue
        filtered.append(s)

    if not filtered:
        return [], [], {"method": retrieval_mode, "top_k": 0, "ood_status": "unknown"}

    sig_list = (
        [str(x) for x in signal_names]
        if signal_names is not None
        else [str(x) for x in filtered[0].get("signal_names", [])]
    )
    mode = str(retrieval_mode).strip().lower()

    if mode in ("all", "stratified"):
        chosen = select_reference_examples(
            filtered,
            query_X=query_X,
            signal_names=sig_list,
            query_X_summary=query_X_summary,
            retrieval_mode=mode,
            top_k=top_k,
        )
        return chosen, [0.0] * len(chosen), {
            "method": mode,
            "metric": "none",
            "top_k": len(chosen),
            "ood_status": "not_measured",
        }

    if query_X_summary is not None:
        q_sum = query_X_summary
    elif query_X is not None:
        q_sum = _compute_summary_from_matrix(query_X, sig_list, digits=6)
    else:
        raise ValueError(f"retrieval_mode='{retrieval_mode}' requires query_X_summary or query_X")

    if mode in ("lnca_l1", "lnca_l2", "lnca_acc_l1", "lnca_acc_l2"):
        target_mode = "accuracy" if "_acc_" in mode else "combo"
        metric = "l1" if mode.endswith("_l1") else "l2"
        retriever = get_or_fit_lnca_retriever(
            reference_samples=filtered,
            signal_names=sig_list,
            rank=lnca_rank,
            target_mode=target_mode,
            seed=lnca_seed,
        )
        return retriever.retrieve_top_k(q_sum, top_k=top_k, metric=metric, clip_query=True)

    if mode == "knn":
        ref_vecs = []
        for s in filtered:
            s_sum_existing = _sample_summary(s)
            if s_sum_existing is not None:
                ref_vecs.append(_summary_feature_vector_from_dict(s_sum_existing, sig_list))
            else:
                s_sum = _compute_summary_from_matrix(_sample_signals(s), sig_list, digits=6)
                ref_vecs.append(_summary_feature_vector_from_dict(s_sum, sig_list))
        mat = np.vstack(ref_vecs)
        q_vec = _summary_feature_vector_from_dict(q_sum, sig_list)
        mu = np.mean(mat, axis=0)
        sd = np.maximum(np.std(mat, axis=0, ddof=0), 0.01)
        z_mat = (mat - mu) / sd
        z_q = np.clip((q_vec - mu) / sd, -5.0, 5.0)
        dists = np.sqrt(np.sum((z_mat - z_q[None, :]) ** 2, axis=1))
        k_eff = max(1, min(int(top_k), len(filtered)))
        order = np.argsort(dists, kind="mergesort")[:k_eff]
        chosen = [filtered[int(i)] for i in order]
        top_d = [round(float(dists[int(i)]), 4) for i in order]
        return chosen, top_d, {
            "method": "Clamped-ZScore(floor=0.01) + Euclidean(L2)",
            "metric": "l2",
            "embedding_dim": int(mat.shape[1]),
            "top_k": k_eff,
            "nearest_dist": top_d[0],
            "median_top10_dist": round(float(np.median(top_d[: min(10, len(top_d))])), 4),
            "ood_status": "not_calibrated",
        }

    raise ValueError(f"Unsupported retrieval_mode='{retrieval_mode}'")


def assert_zero_prompt_leakage(system_prompt: str, context_json_str: str) -> None:
    """Raise `AssertionError` if any partitioner or transform name leaks into System Prompt or Context."""
    combined = (system_prompt + "\n" + context_json_str).lower()
    leaked = [tok for tok in FORBIDDEN_LEAKAGE_TOKENS if tok.lower() in combined]
    if leaked:
        raise AssertionError(f"Zero-leakage violation: found forbidden dataset regime tokens {leaked} in prompt!")


def build_zero_leakage_system_prompt(
    signal_names: list[str] | None = None,
    entries: list[AlgoEntry] | None = None,
    include_predicted_scores: bool = False,
) -> str:
    """Build a 100% static, zero-leakage System Prompt (ideal for Prompt Caching & OOD generalization).

    Contains ONLY:
      1. Role, task, and OOD-aware reasoning rules (no partition/transform label hints).
      2. Neutral statistical/physical definitions of the 15 `t = 0` client signals.
      3. Original paper aggregation mechanisms of the 12 candidate algorithms (`T1..T6`).
      4. Input Context JSON specification and mandatory JSON Output contract.
    Reference examples are placed in the User Context (`build_zero_leakage_context_payload`) so the
    System Prompt remains 100% identical across every query and contains zero partition-to-algo rules.
    """
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    m_algos = len(algos)
    sig_list = (
        [str(s) for s in signal_names]
        if signal_names is not None
        else list(SIGNAL_NEUTRAL_GUIDE_VI.keys())
    )
    d_sig = len(sig_list)

    sig_lines = [
        f"  {idx:2d}. `{s_name}` (hang {idx - 1}): "
        f"{SIGNAL_NEUTRAL_GUIDE_VI.get(s_name, 'Tin hieu thong ke du lieu cuc bo tinh tai t = 0.')}"
        for idx, s_name in enumerate(sig_list, start=1)
    ]
    signals_block = "\n".join(sig_lines)

    algo_lines = [
        f"- Chi so {e.algo_id}: {e.name} [{e.paper_ref}] ({e.group})\n"
        f"  + Co che tong hop goc: {e.mechanism_desc_vi}"
        for e in algos
    ]
    algo_block = "\n".join(algo_lines)

    input_contract = {
        "query": {
            "num_clients": "So nguyen duong K: so client tham gia phien hoc lien ket hien tai.",
            "algo_index_map": f"Anh xa chi so '1'..'{m_algos}' sang ten chinh xac cua {m_algos} thuat toan.",
            "signal_names": f"Danh sach {d_sig} ten tin hieu theo dung thu tu hang 0..{d_sig - 1}.",
            "data_signals_summary": "Thong ke {mean, std, min, max} ngang qua K client cho tung tin hieu.",
            "data_signals": f"Ma tran so thuc [{d_sig} x K] cua bai toan truy van tinh tai t = 0.",
        },
        "retrieval_meta": {
            "method": "Phuong phap chieu khong gian va do khoang cach tim lang gieng (vi du L-NCA + Manhattan L1).",
            "nearest_dist": "Khoang cach tu mau truy van toi mau tham chieu gan nhat.",
            "median_top10_dist": "Trung vi khoang cach cua 10 mau tham chieu gan nhat.",
            "intra_regime_p99_threshold": "Nguong khoang cach phan vi 99% giua hai mau cung che do du lieu.",
            "ood_status": "'in_distribution' neu mau truy van nam sat kho tham chieu, hoac 'out_of_distribution' neu nam xa.",
        },
        "nearest_reference_examples": (
            f"Danh sach Top-K mau lich su gan nhat (sap tang dan theo khoang cach dist). "
            f"Moi mau gom: rank, dist, X_stat ([{d_sig} x 4] gom [mean, std, min, max]), "
            f"accuracy_mean ([{m_algos}] do chinh xac hoi tu cua 12 thuat toan 1..{m_algos}), "
            "best_algo_id va top3_algo_ids."
        ),
    }

    output_contract: dict[str, str] = {
        "selected_algo_id": f"So nguyen duy nhat trong [1, {m_algos}] chi dinh thuat toan duoc chon.",
        "selected_algo_name": "Ten chinh xac khop voi selected_algo_id trong algo_index_map.",
    }
    if include_predicted_scores:
        output_contract["predicted_scores"] = (
            f"Danh sach {m_algos} so thuc uoc luong do chinh xac trung binh ky vong [A_1, ..., A_{m_algos}]."
        )
        example_out = (
            '{"selected_algo_id": 5, "selected_algo_name": "FedA2W", '
            '"predicted_scores": [0.61, 0.62, 0.59, 0.60, 0.65, 0.63, 0.42, 0.64, 0.45, 0.58, 0.54, 0.63]}'
        )
    else:
        example_out = '{"selected_algo_id": 5, "selected_algo_name": "FedA2W"}'

    return (
        "# 1. VAI TRO VA NHIEM VU\n"
        "- Vai tro: Ban la bo chon thuat toan tong hop mo hinh toan cuc cho he thong Hoc lien ket.\n"
        f"- Nhiem vu: Dua tren {d_sig} tin hieu thong ke cuc bo tai t = 0 cua bai toan truy van (`query`), "
        "nguyen ly toan hoc cua 12 thuat toan ung vien, va bang ket qua thuc nghiem cua cac mau lich su gan nhat "
        f"(`nearest_reference_examples`), hay chon DUNG 1 thuat toan trong `1..{m_algos}` cho do chinh xac hoi tu "
        "trung binh (`accuracy_mean`) cao nhat va on dinh nhat (tranh cac thuat toan de sup do).\n\n"
        f"# 2. DINH NGHIA {d_sig} TIN HIEU DU LIEU CUC BO TAI t = 0\n"
        f"{signals_block}\n\n"
        f"# 3. NGUYEN LY TOAN HOC CUA {m_algos} THUAT TOAN UNG VIEN (1..{m_algos})\n"
        f"{algo_block}\n\n"
        "# 4. QUY TAC SUY LUAN TONG QUAT HOA\n"
        "1. Khong gia dinh bai toan truy van thuoc mot khuon mau co dinh nao; hay doc truc tiep cac truc so lieu "
        "trong `query.data_signals_summary` va `query.data_signals` (do chenh lech co mau, muc do lech phan phoi nhan, "
        "tuong dong phan phoi giua cac may, muc nhieu/lech mien anh va muc mau thuan nhan-dac trung).\n"
        "2. Kiem tra `retrieval_meta.ood_status` va khoang cach `dist` cua cac mau trong `nearest_reference_examples`:\n"
        "   - Khi `ood_status == 'in_distribution'` (khoang cach nho hon nguong): uu tien cao bang `accuracy_mean` "
        "cua nhom mau co `dist` nho nhat, chu y tinh on dinh trung binh va tranh thuat toan co phuong sai suy giam manh.\n"
        "   - Khi `ood_status == 'out_of_distribution'` (khoang cach lon hon nguong): khong bam cung vao 1 mau don le; "
        "ket hop xu huong trung binh cua cac mau gan nhat voi phan tich nguyen ly co che tong hop o Muc 3.\n"
        "3. Luon tra ve DUY NHAT 1 doi tuong JSON hop le (hoac goi dung tool `select_fl_algorithm`), khong kem giai thich ngoai JSON.\n\n"
        "# 5. QUY UOC DAU VAO VA DAU RA\n"
        "## 5.1. Cau truc JSON dau vao (User Context):\n"
        f"{json.dumps(input_contract, ensure_ascii=False, indent=2)}\n\n"
        "## 5.2. Cau truc JSON dau ra bat buoc:\n"
        f"{json.dumps(output_contract, ensure_ascii=False, indent=2)}\n"
        f"Vi du dau ra hop le: {example_out}\n"
    )


def build_zero_leakage_context_payload(
    *,
    query_X: list[list[float]],
    signal_names: list[str],
    nearest_examples: list[dict[str, Any]],
    nearest_dists: list[float],
    retrieval_meta: dict[str, Any],
    query_X_summary: dict[str, dict[str, float]] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    signal_repr: str = "summary",
) -> dict[str, Any]:
    """Build strictly leak-free User Context JSON containing the query + Top-K neighbors with `accuracy_mean`."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    sig_list = [str(s) for s in signal_names]
    if not sig_list:
        raise ValueError("signal_names must be non-empty")
    if len(query_X) != len(sig_list):
        raise ValueError(f"query_X row count ({len(query_X)}) != signal_names ({len(sig_list)})")
    k_clients = len(query_X[0]) if query_X else 0
    if k_clients <= 0:
        raise ValueError("query_X must have at least 1 client column")

    rounded_x = _round_nested(query_X, digits=round_digits)
    summary_obj = (
        query_X_summary
        if query_X_summary is not None
        else _compute_summary_from_matrix(query_X, sig_list, digits=round_digits)
    )

    ref_records: list[dict[str, Any]] = []
    for rank_idx, (s, d_val) in enumerate(zip(nearest_examples, nearest_dists), start=1):
        a_vec = [round(float(a), round_digits) for a in _sample_accuracy_mean(s)]
        ranked = s.get("top3_algo_ids")
        if not ranked:
            order = sorted(range(len(a_vec)), key=lambda i: (-a_vec[i], i))
            ranked = [i + 1 for i in order[:3]]
        rec: dict[str, Any] = {
            "rank": rank_idx,
            "dist": round(float(d_val), 4),
        }
        if signal_repr in ("summary", "both"):
            rec["X_stat"] = _compact_summary_rows(s, sig_list, digits=round_digits)
        if signal_repr in ("matrix", "both"):
            rec["X"] = _round_nested(_sample_signals(s), digits=round_digits)
        rec["accuracy_mean"] = a_vec
        rec["best_algo_id"] = int(s["best_algo_id"])
        rec["top3_algo_ids"] = [int(x) for x in ranked[:3]]
        ref_records.append(rec)

    return {
        "query": {
            "num_clients": int(k_clients),
            "algo_index_map": get_algo_index_map(algos),
            "signal_names": sig_list,
            "data_signals_summary": summary_obj,
            "data_signals": rounded_x,
        },
        "retrieval_meta": retrieval_meta,
        "nearest_reference_examples": ref_records,
    }


def build_zero_leakage_prompt_bundle(
    *,
    nearest_examples: list[dict[str, Any]],
    nearest_dists: list[float],
    retrieval_meta: dict[str, Any],
    query_X: list[list[float]],
    signal_names: list[str],
    query_X_summary: dict[str, dict[str, float]] | None = None,
    entries: list[AlgoEntry] | None = None,
    round_digits: int = 4,
    signal_repr: str = "summary",
    include_predicted_scores: bool = False,
    verify_zero_leakage: bool = True,
) -> dict[str, Any]:
    """Return strictly zero-leakage `{'system_prompt', 'context', 'context_json_str', 'messages'}`."""
    algos = list(entries) if entries is not None else list(ALL12_CATALOG)
    sys_prompt = build_zero_leakage_system_prompt(
        signal_names=signal_names,
        entries=algos,
        include_predicted_scores=include_predicted_scores,
    )
    ctx_obj = build_zero_leakage_context_payload(
        query_X=query_X,
        signal_names=signal_names,
        nearest_examples=nearest_examples,
        nearest_dists=nearest_dists,
        retrieval_meta=retrieval_meta,
        query_X_summary=query_X_summary,
        entries=algos,
        round_digits=round_digits,
        signal_repr=signal_repr,
    )
    ctx_json_str = json.dumps(ctx_obj, ensure_ascii=False, separators=(",", ":"))
    if verify_zero_leakage:
        assert_zero_prompt_leakage(sys_prompt, ctx_json_str)
    return {
        "system_prompt": sys_prompt,
        "context": ctx_obj,
        "context_json_str": ctx_json_str,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": ctx_json_str},
        ],
    }
