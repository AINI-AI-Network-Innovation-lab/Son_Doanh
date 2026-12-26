"""Branch 1B: Class-permutation-invariant label shape signals and Haar orthogonal label sketch."""

from __future__ import annotations

import math

import numpy as np

from llm_selector.signals.specs import LOG_IR_CAP, PRIVACY_MIN_CLASS_COUNT


def sample_haar_orthogonal_matrix(dim: int, secret_seed: int) -> np.ndarray:
    """Generate a random orthogonal matrix `Q in O(dim)` from Haar measure (Mezzadri, 2007)."""
    rng = np.random.default_rng(int(secret_seed))
    gaussian = rng.normal(0.0, 1.0, size=(int(dim), int(dim))).astype(np.float64)
    q_mat, r_mat = np.linalg.qr(gaussian)
    diag_signs = np.sign(np.diag(r_mat))
    diag_signs[diag_signs == 0.0] = 1.0
    return q_mat * diag_signs[None, :]


def compute_label_shape_signals(
    lbls_np: np.ndarray,
    num_classes: int,
    q_haar: np.ndarray,
) -> dict[str, object]:
    """Compute `S_entropy`, `HD_uniform`, `m_missing_tau5`, `log_IR_capped`, and Haar sketch `q_tilde`."""
    c_total = int(num_classes)
    n_k = int(lbls_np.shape[0])
    unif = np.full(c_total, 1.0 / float(c_total), dtype=np.float64)
    sqrt_unif = np.sqrt(unif)
    ln_c = math.log(float(c_total)) if c_total > 1 else 1.0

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

    q_vec = counts / float(n_k)
    q_tilde = q_haar @ (q_vec - unif)
    return {
        "S_entropy": s_entropy,
        "HD_uniform": hd_uniform,
        "m_missing_tau5": m_missing_tau5,
        "log_IR_capped": log_ir_capped,
        "q_tilde": q_tilde,
        "q_tilde_norm": float(np.linalg.norm(q_tilde)),
    }
