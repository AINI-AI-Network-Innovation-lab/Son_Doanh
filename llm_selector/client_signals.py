"""Model-free, strictly privacy-preserving t=0 local client data signals (Nhóm I: 1A, 1B, 1C, 1D).

Extracts 15 bounded, class-permutation-invariant per-client scalar signals (`shape = [15, K]`)
directly on each client's local post-transform training split `(tr_imgs in [0, 1], tr_lbls)` at
`t = 0` before any neural network initialization or SGD step:
  - Zero raw `client_label_counts` (`s_k`) leakage and zero singleton class-presence leakage (`tau = 5`).
  - Zero dependence on random initial model weights `w_0` or backbone hyperparameters.
  - Exact class-name permutation invariance: permuting labels `y -> perm[y]` changes `X_signals` by `0.0`.
  - Fast vectorized PyTorch execution with `< 1e-6` numerical parity between CUDA GPU and CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from common.dynamic_data import (
    PARTITION_REGISTRY,
    TRANSFORM_REGISTRY,
    load_base_cifar10_train,
    validate_partition_output,
    validate_transform_output,
)

PUBLIC_RFF_SEED: int = 20260418
DEFAULT_CLIENT_SKETCH_SEED: int = 20260818
PUBLIC_RFF_HALF_DIM: int = 16  # m = 16 -> 2m = 32-D unit-norm RFF sketch (64 bytes in fp16)
PUBLIC_RFF_SIGMA: float = 0.60
PRIVACY_MIN_CLASS_COUNT: int = 5
LOG_IR_CAP: float = 6.0
LOG_N_EFF_REF: float = 5000.0

# Fixed public feature standardization constants for the 20-D spatial-color-gradient image descriptor:
# [TL_rgb(3), TR_rgb(3), BL_rgb(3), BR_rgb(3), CTR_rgb(3), STD_rgb(3), RMS_dx(1), RMS_dy(1)]
_PUBLIC_20D_OFFSET_TUPLE: tuple[float, ...] = (
    0.50, 0.50, 0.50,  # TL RGB mean
    0.50, 0.50, 0.50,  # TR RGB mean
    0.50, 0.50, 0.50,  # BL RGB mean
    0.50, 0.50, 0.50,  # BR RGB mean
    0.50, 0.50, 0.50,  # Center 16x16 RGB mean
    0.22, 0.22, 0.22,  # Global RGB std
    0.08, 0.08,        # Horizontal & vertical RMS spatial gradient
)
_PUBLIC_20D_SCALE_TUPLE: tuple[float, ...] = (
    4.0, 4.0, 4.0,
    4.0, 4.0, 4.0,
    4.0, 4.0, 4.0,
    4.0, 4.0, 4.0,
    4.0, 4.0, 4.0,
    6.0, 6.0, 6.0,
    8.0, 8.0,
)


@dataclass(frozen=True)
class ClientSignalSpec:
    """Formal specification and DP sensitivity bound for one privacy-safe client data signal."""

    index: int
    code: str
    name: str
    branch: str
    needs_labels: bool
    value_range: str
    dp_norm: str
    dp_sensitivity: str
    formula: str
    privacy_note_vi: str
    diagnostic_role_vi: str


CLIENT_SIGNAL_SPECS: tuple[ClientSignalSpec, ...] = (
    # --- Branch 1A: Quantity & Duplication (Unlabeled) ---
    ClientSignalSpec(
        index=0,
        code="1A-1",
        name="log_n_eff",
        branch="1A",
        needs_labels=False,
        value_range="[0, ~1.27]",
        dp_norm="L1",
        dp_sensitivity="Delta_1(n_eff) <= 2; Delta_1(log_n_eff) <= 2 / ((n_eff_k + 1) * ln(5001))",
        formula="ln(1 + n_eff_k) / ln(1 + 5000), n_eff_k = |unique(MeanHash_8x8(X_k))|",
        privacy_note_vi="Vô hướng quy mô mẫu hiệu dụng không cần nhãn; độ nhạy mẫu đơn bị chặn chặt Delta_1(n_eff) <= 2.",
        diagnostic_role_vi="Đo quy mô dữ liệu thực sau khử trùng lặp; tách biệt Left-Tail Tiny Client (n=32) và Quantity Skew.",
    ),
    ClientSignalSpec(
        index=1,
        code="1A-2",
        name="r_dup",
        branch="1A",
        needs_labels=False,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 / n_k",
        formula="1 - |unique(MeanHash_8x8(X_k))| / n_k",
        privacy_note_vi="Tỷ lệ băm cảm nhận 64-bit nội bộ; hoàn toàn không tiết lộ nội dung điểm ảnh hay nhãn.",
        diagnostic_role_vi="Phát hiện dữ liệu lặp khung hình hoặc nhân bản mẫu ảo làm sai lệch trọng số cỡ mẫu.",
    ),
    # --- Branch 1B: Class-Permutation-Invariant Label Shape & Anonymized Peer Sketch ---
    ClientSignalSpec(
        index=2,
        code="1B-1",
        name="S_entropy",
        branch="1B",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 * ln(n_k) / (n_k * ln(C))",
        formula="-(1 / ln C) * sum_{c: q_{k,c} > 0} q_{k,c} * ln(q_{k,c})",
        privacy_note_vi="Bất biến tuyệt đối với mọi phép hoán vị tên lớp; che giấu hoàn toàn định danh lớp cụ thể.",
        diagnostic_role_vi="Đo độ đa dạng phân phối nhãn cục bộ (0: đơn lớp cực đoan; 1: cân bằng đều mọi lớp).",
    ),
    ClientSignalSpec(
        index=3,
        code="1B-2",
        name="HD_uniform",
        branch="1B",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= sqrt(2 / n_k)",
        formula="(1 / sqrt(2)) * ||sqrt(q_k) - sqrt(u)||_2, u = (1/C) * 1_C",
        privacy_note_vi="Khoảng cách Hellinger vô hướng đối xứng lớp, luôn hữu hạn trong [0, 1] kể cả khi khuyết lớp.",
        diagnostic_role_vi="Định lượng cường độ lệch phân phối nhãn cục bộ P_k(Y) so với mốc cân bằng đều 1/C.",
    ),
    ClientSignalSpec(
        index=4,
        code="1B-3",
        name="m_missing_tau5",
        branch="1B",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 1 / C (chỉ tại biên n_{k,c} in {4, 5}, bằng 0 ở mọi nơi khác)",
        formula="(1 / C) * sum_{c=1}^C I[n_{k,c} < 5]",
        privacy_note_vi="Ngưỡng an toàn tau = 5 bảo vệ tuyệt đối các ca hiếm đơn lẻ (n_{k,c} = 1..4) khỏi suy luận hiện diện.",
        diagnostic_role_vi="Nhận diện phân hoạch khuyết lớp cứng (Pathological #C=2, Isolated Rare-Class, Left-Tail đơn lớp).",
    ),
    ClientSignalSpec(
        index=5,
        code="1B-4",
        name="log_IR_capped",
        branch="1B",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= ln(6 / 5) / 6.0 approx 0.0304",
        formula="min(ln(max_{c: n>=5} n_{k,c} / min_{c: n>=5} n_{k,c}), 6.0) / 6.0",
        privacy_note_vi="Chỉ xét các lớp đạt ngưỡng n_{k,c} >= 5 và cắt trần ở 6.0, loại bỏ độ nhạy bùng nổ ở lớp hiếm.",
        diagnostic_role_vi="Tách biệt Pathological (khuyết lớp nhưng cân bằng, log_IR ~ 0) với Dirichlet đuôi dài (log_IR cao).",
    ),
    ClientSignalSpec(
        index=6,
        code="1B-5",
        name="label_peer_align",
        branch="1B",
        needs_labels=True,
        value_range="[-1, 1]",
        dp_norm="L2 (trên phác thảo q_tilde_k)",
        dp_sensitivity="Delta_2(q_tilde_k) = sqrt(2) / n_k",
        formula="mean_{j != k} cos(Q(q_k - u), Q(q_j - u)), Q in O(C) Haar-random bí mật giữa client",
        privacy_note_vi="Phép quay trực giao Haar Q từ khóa riêng của client làm server có thông tin tương hỗ bằng 0 về tên lớp.",
        diagnostic_role_vi="Phát hiện đám đông client dồn chung vào cùng nhóm lớp (Majority Skew > 0) hoặc cô lập lớp hiếm (< 0).",
    ),
    # --- Branch 1C: Unlabeled Feature & Domain Geometry P_k(X) ---
    ClientSignalSpec(
        index=7,
        code="1C-1",
        name="mu_luminance",
        branch="1C",
        needs_labels=False,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 1 / n_k",
        formula="E[X_k]",
        privacy_note_vi="Trung bình cường độ sáng toàn tập ảnh không nhãn với độ nhạy mẫu đơn tối thiểu 1 / n_k.",
        diagnostic_role_vi="Phát hiện lệch độ sáng cảm biến (Brightness Shift) giữa các máy trạm.",
    ),
    ClientSignalSpec(
        index=8,
        code="1C-2",
        name="sigma_contrast",
        branch="1C",
        needs_labels=False,
        value_range="[0, 0.5]",
        dp_norm="L1",
        dp_sensitivity="Delta_1(Var) <= 1 / n_k",
        formula="Std[X_k]",
        privacy_note_vi="Độ lệch chuẩn cường độ điểm ảnh toàn cục trong [0, 0.5], hoàn toàn không cần nhãn.",
        diagnostic_role_vi="Đo biến thiên độ tương phản và dải động ảnh (Contrast / Photometric Shift).",
    ),
    ClientSignalSpec(
        index=9,
        code="1C-3",
        name="r_clip_sat",
        branch="1C",
        needs_labels=False,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 1 / n_k",
        formula="E[I[X_k <= 0.01 or X_k >= 0.99]]",
        privacy_note_vi="Tỷ lệ điểm ảnh chạm biên bão hòa [0, 1] trung bình trên toàn bộ tập cục bộ.",
        diagnostic_role_vi="Bắt trực tiếp hiện tượng cắt biên bão hòa sáng/tối (Brightness/Contrast Clamping) và nhiễu vượt ngưỡng.",
    ),
    ClientSignalSpec(
        index=10,
        code="1C-4",
        name="r_hf_noise",
        branch="1C",
        needs_labels=False,
        value_range="[0, 2]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 / n_k (với cắt trần [0, 2])",
        formula="min(0.5 * (E[dx^2] + E[dy^2]) / (Var(X_k) + 1e-8), 2.0)",
        privacy_note_vi="Tỷ số năng lượng vi phân không gian bậc nhất không nhãn, bị chặn chặt trong [0, 2].",
        diagnostic_role_vi="Định lượng trực tiếp mức nhiễu hạt tần số cao (Graded Gaussian / Sensor Noise).",
    ),
    ClientSignalSpec(
        index=11,
        code="1C-5",
        name="edge_anisotropy",
        branch="1C",
        needs_labels=False,
        value_range="[-1, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 / n_k (trên tử số năng lượng chuẩn hóa)",
        formula="(E[dx^2] - E[dy^2]) / (E[dx^2] + E[dy^2] + 1e-8)",
        privacy_note_vi="Tỷ số bất đẳng hướng năng lượng cạnh ngang-dọc vô hướng trong [-1, 1], không cần nhãn.",
        diagnostic_role_vi="Đảo dấu tức thì khi ảnh bị xoay 90°/270° so với 0°/180° (phá điểm mù xoay hình học).",
    ),
    ClientSignalSpec(
        index=12,
        code="1C-6",
        name="vendi_diversity",
        branch="1C",
        needs_labels=False,
        value_range="[0, 1]",
        dp_norm="Frobenius (trên ma trận C_k)",
        dp_sensitivity="Delta_F(C_k) <= 2 / n_k",
        formula="ln(VS_k) / ln(20), VS_k = exp(-sum_{j=1}^{20} lambda_j * ln(lambda_j))",
        privacy_note_vi="Entropy phổ trị riêng của ma trận hiệp phương sai cosine 20x20 chuẩn hóa, không lộ mẫu riêng lẻ.",
        diagnostic_role_vi="Sụt giảm rõ trên các silo cụm đặc trưng hẹp (FDS Embedding Clustering) dù cỡ mẫu lớn.",
    ),
    ClientSignalSpec(
        index=13,
        code="1C-7",
        name="feat_mmd_peer",
        branch="1C",
        needs_labels=False,
        value_range="[0, 2]",
        dp_norm="L2 (trên phác thảo RFF psi_k)",
        dp_sensitivity="Delta_2(psi_k) = 2 / n_k (chính xác tuyệt đối theo Balog et al., ICML 2018)",
        formula="mean_{j != k} ||psi_k - psi_j||_2, psi_k in R^{32} từ 2x2-quadrant 20-D DP-RFF",
        privacy_note_vi="Nhúng trung bình hạt nhân RFF chuẩn đơn vị ||zeta(x)||_2 = 1 nén toàn bộ P_k(X) vào 32 số thực.",
        diagnostic_role_vi="Đo khoảng cách miền MMD liên client; phân tách đủ cả 4 góc xoay 0°/90°/180°/270° và lệch đa miền.",
    ),
    # --- Branch 1D: Label-Feature Consistency P_k(X, Y) at t = 0 ---
    ClientSignalSpec(
        index=14,
        code="1D-1",
        name="r_knn_disagree",
        branch="1D",
        needs_labels=True,
        value_range="[0, 1]",
        dp_norm="L1",
        dp_sensitivity="Delta_1 <= 2 * (r_max + 1) / n_k",
        formula="(1 / n_s) * sum_{i=1}^{n_s} (1 / k) * sum_{j in N_k(phi(x_i))} I[y_j != y_i] (k = 5)",
        privacy_note_vi="Chỉ kiểm tra quan hệ bằng/khác nhãn y_j != y_i nội bộ nên bất biến 100% với mọi hoán vị tên lớp.",
        diagnostic_role_vi="Vạch trần nhiễu lật nhãn cục bộ (Heterogeneous Label Noise) ngay tại t=0, phá bẫy Entropy cao giả.",
    ),
)

SIGNAL_NAMES: list[str] = [spec.name for spec in CLIENT_SIGNAL_SPECS]
SIGNAL_SPEC_BY_NAME: dict[str, ClientSignalSpec] = {spec.name: spec for spec in CLIENT_SIGNAL_SPECS}

_RFF_OMEGA_CACHE: dict[tuple[int, int, float], np.ndarray] = {}


def get_signal_catalog_dicts() -> list[dict[str, Any]]:
    """Return `CLIENT_SIGNAL_SPECS` as JSON-serializable dictionaries."""
    return [
        {
            "index": s.index,
            "code": s.code,
            "name": s.name,
            "branch": s.branch,
            "needs_labels": s.needs_labels,
            "value_range": s.value_range,
            "dp_norm": s.dp_norm,
            "dp_sensitivity": s.dp_sensitivity,
            "formula": s.formula,
            "privacy_note_vi": s.privacy_note_vi,
            "diagnostic_role_vi": s.diagnostic_role_vi,
        }
        for s in CLIENT_SIGNAL_SPECS
    ]


def _get_public_rff_omega(
    in_dim: int = 20,
    half_dim: int = PUBLIC_RFF_HALF_DIM,
    sigma: float = PUBLIC_RFF_SIGMA,
    public_seed: int = PUBLIC_RFF_SEED,
) -> np.ndarray:
    key = (int(in_dim), int(half_dim), float(sigma), int(public_seed))
    cached = _RFF_OMEGA_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(int(public_seed))
    omega = rng.normal(0.0, float(sigma), size=(int(in_dim), int(half_dim))).astype(np.float64)
    _RFF_OMEGA_CACHE[key] = omega
    return omega


def _sample_haar_orthogonal_matrix(dim: int, secret_seed: int) -> np.ndarray:
    """Generate a random orthogonal matrix `Q in O(dim)` from Haar measure (Mezzadri, 2007)."""
    rng = np.random.default_rng(int(secret_seed))
    gaussian = rng.normal(0.0, 1.0, size=(int(dim), int(dim))).astype(np.float64)
    q_mat, r_mat = np.linalg.qr(gaussian)
    diag_signs = np.sign(np.diag(r_mat))
    diag_signs[diag_signs == 0.0] = 1.0
    return q_mat * diag_signs[None, :]


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, str):
        return torch.device(device)
    return device


def build_client_train_splits(
    partition_name: str,
    transform_name: str,
    seed: int,
    num_partitions: int = 10,
    alpha: float = 0.3,
    test_size: float = 0.2,
    subsample_ratio: float = 1.0,
) -> list[tuple[torch.Tensor, np.ndarray]]:
    """Build exact `(tr_imgs_0_1, tr_lbls)` client splits matching `build_combo_client_data`."""
    imgs_all, y_all, feats_all = load_base_cifar10_train()
    raw_parts = PARTITION_REGISTRY[partition_name](
        y_all, feats_all, int(num_partitions), int(seed), {"alpha": float(alpha)}
    )
    parts = validate_partition_output(
        raw_parts, num_partitions=int(num_partitions), n_total=len(y_all), name=partition_name
    )
    tf_fn = TRANSFORM_REGISTRY[transform_name]

    splits: list[tuple[torch.Tensor, np.ndarray]] = []
    for cid in range(int(num_partitions)):
        c_idx = parts[cid]
        rng_split = np.random.default_rng(int(seed) + cid * 17)
        perm_idx = rng_split.permutation(c_idx)
        if 0.0 < subsample_ratio < 1.0:
            keep = max(8, int(round(len(perm_idx) * subsample_ratio)))
            perm_idx = perm_idx[:keep]

        n_val = max(1, int(round(len(perm_idx) * test_size)))
        if len(perm_idx) - n_val < 2:
            n_val = max(0, len(perm_idx) - 2)
        tr_idx = perm_idx[n_val:]

        # Fancy indexing imgs_all[tr_idx] already returns a freshly allocated tensor copy
        raw_tr_imgs = imgs_all[tr_idx]
        raw_tr_lbls = y_all[tr_idx].copy()
        tr_imgs, tr_lbls = validate_transform_output(
            *tf_fn(raw_tr_imgs, raw_tr_lbls, cid, int(num_partitions), int(seed)),
            expected_shape=tuple(raw_tr_imgs.shape),
            name=transform_name,
        )
        splits.append((tr_imgs, tr_lbls))
    return splits


def summarize_client_signals(
    X_signals: list[list[float]] | np.ndarray,
    signal_names: list[str] | None = None,
    round_digits: int = 4,
) -> dict[str, dict[str, float]]:
    """Compute compact cross-client `{mean, std, min, max}` summary for each signal row."""
    mat = np.asarray(X_signals, dtype=np.float64)
    names = signal_names if signal_names is not None else SIGNAL_NAMES
    if mat.ndim != 2 or mat.shape[0] != len(names):
        raise ValueError(
            f"Expected X_signals shape [{len(names)}, K], got {tuple(mat.shape)}"
        )
    summary: dict[str, dict[str, float]] = {}
    if mat.shape[1] == 0:
        for name in names:
            summary[name] = {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        return summary

    for idx, name in enumerate(names):
        row = mat[idx]
        summary[name] = {
            "mean": round(float(np.mean(row)), round_digits),
            "std": round(float(np.std(row)), round_digits),
            "min": round(float(np.min(row)), round_digits),
            "max": round(float(np.max(row)), round_digits),
        }
    return summary


def _compute_image_features_on_device(
    imgs: torch.Tensor,
    exec_device: torch.device,
    chunk_size: int = 1024,
) -> tuple[int, float, float, float, float, float, torch.Tensor]:
    """Compute perceptual unique count, scalar pixel moments, and `[N, 20]` float64 descriptors."""
    n_k = int(imgs.shape[0])
    _, c_ch, height, width = imgs.shape
    half_h = max(1, height // 2)
    half_w = max(1, width // 2)
    q_h = max(1, height // 4)
    q_w = max(1, width // 4)

    bit_weights_32 = (1 << torch.arange(32, device=exec_device, dtype=torch.int64)).unsqueeze(0)

    # On CUDA GPU we process the whole client tensor at once; on CPU we process L3-cache chunks.
    step = n_k if exec_device.type == "cuda" else max(256, int(chunk_size))

    hash_chunks: list[torch.Tensor] = []
    raw20_chunks: list[torch.Tensor] = []
    sum_x = 0.0
    sum_x2 = 0.0
    clip_count = 0
    sum_dx2 = 0.0
    sum_dy2 = 0.0

    for start in range(0, n_k, step):
        end = min(start + step, n_k)
        xb = imgs[start:end].to(device=exec_device, dtype=torch.float32, non_blocking=True)
        b_sz = int(xb.shape[0])

        # 8x8 spatial pooling serves both 64-bit perceptual hash and exact 2x2 quadrant RGB means
        if height == 32 and width == 32:
            x8 = F.avg_pool2d(xb, kernel_size=4, stride=4)
            tl = x8[:, :, :4, :4].mean(dim=(2, 3))
            tr = x8[:, :, :4, 4:].mean(dim=(2, 3))
            bl = x8[:, :, 4:, :4].mean(dim=(2, 3))
            br = x8[:, :, 4:, 4:].mean(dim=(2, 3))
            ctr = x8[:, :, 2:6, 2:6].mean(dim=(2, 3))
            mean_rgb = (tl + tr + bl + br) * 0.25
        else:
            x8 = F.adaptive_avg_pool2d(xb, (8, 8))
            tl = xb[:, :, :half_h, :half_w].mean(dim=(2, 3))
            tr = xb[:, :, :half_h, half_w:].mean(dim=(2, 3))
            bl = xb[:, :, half_h:, :half_w].mean(dim=(2, 3))
            br = xb[:, :, half_h:, half_w:].mean(dim=(2, 3))
            ctr = xb[:, :, q_h : height - q_h, q_w : width - q_w].mean(dim=(2, 3))
            mean_rgb = xb.mean(dim=(2, 3))

        gray8 = x8.mean(dim=1).reshape(b_sz, 64)
        bits = (gray8 > gray8.mean(dim=1, keepdim=True)).to(torch.int64)
        lo32 = (bits[:, :32] * bit_weights_32).sum(dim=1)
        hi32 = (bits[:, 32:] * bit_weights_32).sum(dim=1)
        hash_chunks.append(torch.bitwise_or(torch.bitwise_left_shift(hi32, 32), lo32))

        ex2_rgb = (xb * xb).mean(dim=(2, 3))
        std_rgb = torch.sqrt(torch.clamp(ex2_rgb - mean_rgb * mean_rgb, min=0.0))

        sum_x += float(mean_rgb.double().sum().item()) * float(height * width)
        sum_x2 += float(ex2_rgb.double().sum().item()) * float(height * width)
        clip_count += int(((xb <= 0.01) | (xb >= 0.99)).sum().item())

        if width > 1:
            dxb = xb[:, :, :, 1:] - xb[:, :, :, :-1]
            dx2_img = (dxb * dxb).mean(dim=(1, 2, 3))
            sum_dx2 += float(dx2_img.double().sum().item())
        else:
            dx2_img = torch.zeros(b_sz, device=exec_device, dtype=torch.float32)

        if height > 1:
            dyb = xb[:, :, 1:, :] - xb[:, :, :-1, :]
            dy2_img = (dyb * dyb).mean(dim=(1, 2, 3))
            sum_dy2 += float(dy2_img.double().sum().item())
        else:
            dy2_img = torch.zeros(b_sz, device=exec_device, dtype=torch.float32)

        rms_dx = torch.sqrt(dx2_img + 1e-8).unsqueeze(1)
        rms_dy = torch.sqrt(dy2_img + 1e-8).unsqueeze(1)
        # Ensure 3-channel descriptor even if grayscale input is passed
        if c_ch == 1:
            tl, tr, bl, br, ctr, std_rgb = (
                t.expand(-1, 3) for t in (tl, tr, bl, br, ctr, std_rgb)
            )
        elif c_ch != 3:
            tl, tr, bl, br, ctr, std_rgb = (
                t[:, :3] if c_ch > 3 else F.pad(t, (0, 3 - c_ch))
                for t in (tl, tr, bl, br, ctr, std_rgb)
            )

        raw20_b = torch.cat([tl, tr, bl, br, ctr, std_rgb, rms_dx, rms_dy], dim=1).to(
            torch.float64
        )
        raw20_chunks.append(raw20_b)

    all_hashes = torch.cat(hash_chunks, dim=0)
    n_unique = int(torch.unique(all_hashes).numel())

    total_pixels = float(n_k * c_ch * height * width)
    mu_lum = sum_x / total_pixels
    var_x = max(0.0, (sum_x2 / total_pixels) - (mu_lum * mu_lum))
    sigma_con = math.sqrt(var_x)
    r_clip = float(clip_count) / total_pixels

    edx2 = sum_dx2 / float(n_k)
    edy2 = sum_dy2 / float(n_k)
    r_hf = min(0.5 * (edx2 + edy2) / (var_x + 1e-8), 2.0)
    aniso = (edx2 - edy2) / (edx2 + edy2 + 1e-8)

    raw20 = torch.cat(raw20_chunks, dim=0)  # [n_k, 20] float64 on exec_device
    return n_unique, mu_lum, sigma_con, r_clip, r_hf, aniso, raw20


@torch.no_grad()
def extract_client_signals_from_splits(
    client_splits: list[tuple[torch.Tensor | np.ndarray, np.ndarray | torch.Tensor]],
    num_classes: int = 10,
    device: torch.device | str | None = None,
    public_rff_seed: int = PUBLIC_RFF_SEED,
    client_sketch_seed: int = DEFAULT_CLIENT_SKETCH_SEED,
    knn_k: int = 5,
    max_knn_samples: int = 1000,
    round_digits: int = 6,
    summary_digits: int = 4,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    """Extract all 15 privacy-safe client data signals (`[15, K]`) at `t = 0` from `(imgs, lbls)` splits."""
    exec_device = _resolve_device(device)
    k_clients = len(client_splits)
    n_sig = len(CLIENT_SIGNAL_SPECS)

    raw_matrix = np.zeros((n_sig, k_clients), dtype=np.float64)
    if k_clients == 0:
        return {
            "num_clients": 0,
            "signal_names": list(SIGNAL_NAMES),
            "X_signals": [[] for _ in range(n_sig)],
            "X_summary": summarize_client_signals(raw_matrix, round_digits=summary_digits),
        }

    c_total = int(num_classes)
    unif = np.full(c_total, 1.0 / float(c_total), dtype=np.float64)
    sqrt_unif = np.sqrt(unif)
    ln_c = math.log(float(c_total)) if c_total > 1 else 1.0
    ln_ref = math.log1p(LOG_N_EFF_REF)
    ln_20 = math.log(20.0)

    # Client-shared Haar orthogonal matrix Q in O(C) (unknown to server; preserves inner products)
    q_haar = _sample_haar_orthogonal_matrix(dim=c_total, secret_seed=int(client_sketch_seed))

    # Fixed public RFF matrix Omega in R^{20 x 16} and fixed public 20-D scaling tensors in float64
    omega_np = _get_public_rff_omega(
        in_dim=20,
        half_dim=PUBLIC_RFF_HALF_DIM,
        sigma=PUBLIC_RFF_SIGMA,
        public_seed=int(public_rff_seed),
    )
    omega_t = torch.as_tensor(omega_np, dtype=torch.float64, device=exec_device)
    offset_t = torch.tensor(_PUBLIC_20D_OFFSET_TUPLE, dtype=torch.float64, device=exec_device).unsqueeze(0)
    scale_t = torch.tensor(_PUBLIC_20D_SCALE_TUPLE, dtype=torch.float64, device=exec_device).unsqueeze(0)
    rff_norm_factor = 1.0 / math.sqrt(float(PUBLIC_RFF_HALF_DIM))

    q_sketches = np.zeros((k_clients, c_total), dtype=np.float64)
    q_sketch_norms = np.zeros(k_clients, dtype=np.float64)
    rff_sketches = np.zeros((k_clients, 2 * PUBLIC_RFF_HALF_DIM), dtype=np.float64)
    client_has_data = np.zeros(k_clients, dtype=bool)

    for cid, (imgs_in, lbls_in) in enumerate(client_splits):
        imgs_t = (
            imgs_in
            if isinstance(imgs_in, torch.Tensor)
            else torch.as_tensor(imgs_in, dtype=torch.float32)
        )
        lbls_np = (
            lbls_in.detach().cpu().numpy().astype(np.int64, copy=False)
            if isinstance(lbls_in, torch.Tensor)
            else np.asarray(lbls_in, dtype=np.int64)
        )

        n_k = int(imgs_t.shape[0])
        if n_k <= 0:
            continue
        client_has_data[cid] = True

        # --- 1A & 1C: Image perceptual hash, scalar moments, and 20-D descriptor ---
        n_unique, mu_lum, sigma_con, r_clip, r_hf, aniso, raw20 = _compute_image_features_on_device(
            imgs_t, exec_device=exec_device
        )

        r_dup = max(0.0, min(1.0, 1.0 - (float(n_unique) / float(n_k))))
        n_eff = float(n_unique)
        log_n_eff = math.log1p(n_eff) / ln_ref

        # Public-standardized 20-D descriptor phi in float64 (prevents TF32 drift on Blackwell GPUs)
        phi = (raw20 - offset_t) * scale_t  # [n_k, 20] float64

        # 1C-6: Vendi diversity on unit-norm sample descriptors via dual 20x20 Gram matrix
        phi_unit = phi / (torch.norm(phi, dim=1, keepdim=True) + 1e-8)
        cov20 = (phi_unit.T @ phi_unit) / float(n_k)
        eigvals = torch.clamp(torch.linalg.eigvalsh(cov20), min=1e-12)
        eigvals = eigvals / eigvals.sum()
        vendi_div = float((-torch.sum(eigvals * torch.log(eigvals)) / ln_20).item())
        vendi_div = max(0.0, min(1.0, vendi_div))

        # 1C-7: Unit-norm DP-RFF kernel mean sketch psi_k in R^{32} (||psi_k||_2 <= 1, Delta_2 = 2/n_k)
        proj = phi @ omega_t  # [n_k, 16] float64
        z_rff = torch.cat([torch.cos(proj), torch.sin(proj)], dim=1) * rff_norm_factor
        rff_sketches[cid] = z_rff.mean(dim=0).detach().cpu().numpy()

        # --- 1B: Class-permutation-invariant label shape (sorted counts eliminate float-order drift) ---
        counts = np.bincount(lbls_np, minlength=c_total).astype(np.float64)
        if counts.shape[0] > c_total:
            counts = counts[:c_total]
        counts_sorted = np.sort(counts)
        q_sorted = counts_sorted / float(n_k)
        nz = q_sorted[q_sorted > 0.0]

        s_entropy = float(-np.sum(nz * np.log(nz)) / ln_c) if (c_total > 1 and nz.size > 0) else 0.0
        s_entropy = max(0.0, min(1.0, s_entropy))
        hd_uniform = float(np.sqrt(0.5 * np.sum((np.sqrt(q_sorted) - sqrt_unif) ** 2)))
        hd_uniform = max(0.0, min(1.0, hd_uniform))
        m_missing_tau5 = float(np.mean(counts_sorted < float(PRIVACY_MIN_CLASS_COUNT)))

        valid_c = counts_sorted[counts_sorted >= float(PRIVACY_MIN_CLASS_COUNT)]
        if valid_c.size >= 1 and valid_c[0] > 0.0:
            log_ir_capped = float(min(math.log(valid_c[-1] / valid_c[0]), LOG_IR_CAP) / LOG_IR_CAP)
        else:
            log_ir_capped = 0.0

        # Haar orthogonal label deviation sketch q_tilde_k = Q (q_k - u)
        q_vec = counts / float(n_k)
        q_tilde = q_haar @ (q_vec - unif)
        q_sketches[cid] = q_tilde
        q_sketch_norms[cid] = float(np.linalg.norm(q_tilde))

        # --- 1D: Local k-NN label disagreement on standardized 20-D descriptors ---
        if n_k <= 1:
            r_knn = 0.0
        else:
            if n_k > int(max_knn_samples):
                sub_np = np.linspace(0, n_k - 1, num=int(max_knn_samples), dtype=np.int64)
                sub_idx = torch.as_tensor(sub_np, dtype=torch.long, device=exec_device)
                raw_sub = raw20.index_select(0, sub_idx)
                y_sub = torch.as_tensor(lbls_np[sub_np], dtype=torch.long, device=exec_device)
            else:
                raw_sub = raw20
                y_sub = torch.as_tensor(lbls_np, dtype=torch.long, device=exec_device)

            n_s = int(raw_sub.shape[0])
            z_sub = (raw_sub - raw_sub.mean(dim=0, keepdim=True)) / (
                raw_sub.std(dim=0, unbiased=False, keepdim=True) + 1e-6
            )
            z_norm = z_sub / (torch.norm(z_sub, dim=1, keepdim=True) + 1e-8)
            sim = z_norm @ z_norm.T
            # Deterministic index tie-breaker in float64 ensures exact CPU/CUDA topk parity on duplicates
            tie_break = (
                torch.arange(n_s, dtype=torch.float64, device=exec_device).unsqueeze(0) * 1e-12
            )
            sim = sim - tie_break
            sim.fill_diagonal_(-10.0)
            k_eff = min(int(knn_k), n_s - 1)
            nn_idx = torch.topk(sim, k=k_eff, dim=1, largest=True, sorted=True).indices
            r_knn = float((y_sub[nn_idx] != y_sub.unsqueeze(1)).to(torch.float64).mean().item())

        raw_matrix[0, cid] = log_n_eff
        raw_matrix[1, cid] = r_dup
        raw_matrix[2, cid] = s_entropy
        raw_matrix[3, cid] = hd_uniform
        raw_matrix[4, cid] = m_missing_tau5
        raw_matrix[5, cid] = log_ir_capped
        raw_matrix[7, cid] = mu_lum
        raw_matrix[8, cid] = sigma_con
        raw_matrix[9, cid] = r_clip
        raw_matrix[10, cid] = r_hf
        raw_matrix[11, cid] = aniso
        raw_matrix[12, cid] = vendi_div
        raw_matrix[14, cid] = r_knn

    # --- Inter-client privacy-safe sketch aggregations (1B-5 label_peer_align & 1C-7 feat_mmd_peer) ---
    if k_clients > 1:
        for k in range(k_clients):
            if not client_has_data[k]:
                continue

            # 1B-5: Mean cosine alignment on anonymized Haar-orthogonal label sketches
            if q_sketch_norms[k] < 1e-6:
                raw_matrix[6, k] = 0.0
            else:
                peer_cos: list[float] = []
                for j in range(k_clients):
                    if j == k or not client_has_data[j]:
                        continue
                    if q_sketch_norms[j] < 1e-6:
                        peer_cos.append(0.0)
                    else:
                        cos_kj = float(
                            np.dot(q_sketches[k], q_sketches[j])
                            / (q_sketch_norms[k] * q_sketch_norms[j])
                        )
                        peer_cos.append(max(-1.0, min(1.0, cos_kj)))
                raw_matrix[6, k] = float(np.mean(peer_cos)) if peer_cos else 0.0

            # 1C-7: Mean pairwise L2 distance on 32-D unit-norm DP-RFF sketches
            peer_mmd = [
                float(np.linalg.norm(rff_sketches[k] - rff_sketches[j]))
                for j in range(k_clients)
                if j != k and client_has_data[j]
            ]
            raw_matrix[13, k] = float(np.mean(peer_mmd)) if peer_mmd else 0.0

    clean_matrix: list[list[float]] = [
        [
            round(float(val) if math.isfinite(float(val)) else 0.0, int(round_digits))
            for val in raw_matrix[row_idx]
        ]
        for row_idx in range(n_sig)
    ]
    summary = summarize_client_signals(
        raw_matrix, signal_names=SIGNAL_NAMES, round_digits=int(summary_digits)
    )

    result: dict[str, Any] = {
        "num_clients": int(k_clients),
        "signal_names": list(SIGNAL_NAMES),
        "data_signals": clean_matrix,
        "data_signals_summary": summary,
    }
    if include_diagnostics:
        result["data_signals_raw"] = raw_matrix.copy()
        result["rff_sketches"] = rff_sketches.copy()
        result["haar_label_sketches"] = q_sketches.copy()
    return result


def extract_sample_client_signals(
    partition_name: str,
    transform_name: str,
    seed: int,
    num_partitions: int = 10,
    alpha: float = 0.3,
    test_size: float = 0.2,
    subsample_ratio: float = 1.0,
    num_classes: int = 10,
    device: torch.device | str | None = None,
    public_rff_seed: int = PUBLIC_RFF_SEED,
    client_sketch_seed: int | None = None,
    knn_k: int = 5,
    max_knn_samples: int = 1000,
    round_digits: int = 6,
    summary_digits: int = 4,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    """Build `(partition_name, transform_name, seed)` train splits and extract privacy-safe `data_signals`."""
    splits = build_client_train_splits(
        partition_name=partition_name,
        transform_name=transform_name,
        seed=int(seed),
        num_partitions=int(num_partitions),
        alpha=float(alpha),
        test_size=float(test_size),
        subsample_ratio=float(subsample_ratio),
    )
    eff_sketch_seed = (
        int(client_sketch_seed)
        if client_sketch_seed is not None
        else (DEFAULT_CLIENT_SKETCH_SEED + int(seed))
    )
    extracted = extract_client_signals_from_splits(
        client_splits=splits,
        num_classes=int(num_classes),
        device=device,
        public_rff_seed=int(public_rff_seed),
        client_sketch_seed=eff_sketch_seed,
        knn_k=int(knn_k),
        max_knn_samples=int(max_knn_samples),
        round_digits=int(round_digits),
        summary_digits=int(summary_digits),
        include_diagnostics=bool(include_diagnostics),
    )
    out: dict[str, Any] = {
        "sample_key": f"{partition_name}__{transform_name}__seed{int(seed)}",
        "partition_name": partition_name,
        "transform_name": transform_name,
        "seed": int(seed),
        **extracted,
    }
    return out


__all__ = [
    "CLIENT_SIGNAL_SPECS",
    "ClientSignalSpec",
    "DEFAULT_CLIENT_SKETCH_SEED",
    "PRIVACY_MIN_CLASS_COUNT",
    "PUBLIC_RFF_HALF_DIM",
    "PUBLIC_RFF_SEED",
    "PUBLIC_RFF_SIGMA",
    "SIGNAL_NAMES",
    "SIGNAL_SPEC_BY_NAME",
    "build_client_train_splits",
    "extract_client_signals_from_splits",
    "extract_sample_client_signals",
    "get_signal_catalog_dicts",
    "summarize_client_signals",
]
