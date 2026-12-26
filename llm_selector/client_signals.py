"""Aggregator for the 16 privacy-preserving pre-aggregation client signals (`16 x 4 = 64-D` summary).

Delegates per-branch computations to modular files inside `llm_selector/signals/`:
  - `image_stats.py`: Branch 1A (`log_n_eff`, `r_dup`) + Branch 1C pixel moments + 20-D descriptor.
  - `label_shape.py`: Branch 1B (`S_entropy`, `HD_uniform`, `m_missing_tau5`, `log_IR_capped`) + Haar sketch.
  - `feature_geometry.py`: Branch 1C (`vendi_diversity`, 32-D DP-RFF sketch).
  - `knn_disagreement.py`: Branch 1D (`r_knn_disagree`).
  - `peer_alignment.py`: Cross-client sketches (`label_peer_align`, `feat_mmd_peer`).
  - `pre_update_loss.py`: Branch 1E Signal #16 (`pre_update_loss`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from llm_selector.signals import (
    CLIENT_SIGNAL_SPECS,
    DEFAULT_CLIENT_SKETCH_SEED,
    PRIVACY_MIN_CLASS_COUNT,
    PUBLIC_RFF_HALF_DIM,
    PUBLIC_RFF_SEED,
    PUBLIC_RFF_SIGMA,
    SIGNAL_NAMES,
    SIGNAL_SPEC_BY_NAME,
    ClientSignalSpec,
    build_client_train_splits,
    compute_image_stats_and_raw20,
    compute_knn_disagreement,
    compute_label_shape_signals,
    compute_peer_alignment_signals,
    compute_pre_update_loss_signal,
    compute_vendi_and_rff_sketch,
    get_public_rff_omega,
    get_signal_catalog_dicts,
    make_20d_scaling_tensors,
    resolve_device,
    sample_haar_orthogonal_matrix,
)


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
    model: torch.nn.Module | None = None,
    pre_update_losses: list[float] | np.ndarray | None = None,
    loss_batch_size: int = 256,
    loss_norm_mean: tuple[float, ...] = (0.5, 0.5, 0.5),
    loss_norm_std: tuple[float, ...] = (0.5, 0.5, 0.5),
) -> dict[str, Any]:
    """Extract all 16 privacy-safe client signals (`[16, K]` -> `16x4 = 64-D` summary)."""
    exec_device = resolve_device(device)
    k_clients = len(client_splits)
    n_sig = len(CLIENT_SIGNAL_SPECS)

    raw_matrix = np.zeros((n_sig, k_clients), dtype=np.float64)
    if k_clients == 0:
        return {
            "num_clients": 0,
            "signal_names": list(SIGNAL_NAMES),
            "data_signals": [[] for _ in range(n_sig)],
            "data_signals_summary": summarize_client_signals(
                raw_matrix, round_digits=summary_digits
            ),
        }

    c_total = int(num_classes)
    ln_c = math.log(float(c_total)) if c_total > 1 else 1.0

    q_haar = sample_haar_orthogonal_matrix(dim=c_total, secret_seed=int(client_sketch_seed))
    omega_np = get_public_rff_omega(
        in_dim=20,
        half_dim=PUBLIC_RFF_HALF_DIM,
        sigma=PUBLIC_RFF_SIGMA,
        public_seed=int(public_rff_seed),
    )
    omega_t = torch.as_tensor(omega_np, dtype=torch.float64, device=exec_device)
    offset_t, scale_t = make_20d_scaling_tensors(exec_device)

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
        if int(imgs_t.shape[0]) <= 0:
            continue
        client_has_data[cid] = True

        img_res = compute_image_stats_and_raw20(imgs_t, exec_device=exec_device)
        raw20 = img_res["raw20"]
        geom_res = compute_vendi_and_rff_sketch(raw20, omega_t, offset_t, scale_t)
        lbl_res = compute_label_shape_signals(lbls_np, num_classes=c_total, q_haar=q_haar)
        r_knn = compute_knn_disagreement(
            raw20, lbls_np, exec_device=exec_device, knn_k=knn_k, max_knn_samples=max_knn_samples
        )

        raw_matrix[0, cid] = float(img_res["log_n_eff"])
        raw_matrix[1, cid] = float(img_res["r_dup"])
        raw_matrix[2, cid] = float(lbl_res["S_entropy"])
        raw_matrix[3, cid] = float(lbl_res["HD_uniform"])
        raw_matrix[4, cid] = float(lbl_res["m_missing_tau5"])
        raw_matrix[5, cid] = float(lbl_res["log_IR_capped"])
        raw_matrix[7, cid] = float(img_res["mu_luminance"])
        raw_matrix[8, cid] = float(img_res["sigma_contrast"])
        raw_matrix[9, cid] = float(img_res["r_clip_sat"])
        raw_matrix[10, cid] = float(img_res["r_hf_noise"])
        raw_matrix[11, cid] = float(img_res["edge_anisotropy"])
        raw_matrix[12, cid] = float(geom_res["vendi_diversity"])
        raw_matrix[14, cid] = float(r_knn)

        q_sketches[cid] = lbl_res["q_tilde"]
        q_sketch_norms[cid] = float(lbl_res["q_tilde_norm"])
        rff_sketches[cid] = geom_res["rff_sketch"]

    # Cross-client peer alignment signals (1B-5 & 1C-7)
    label_align, feat_mmd = compute_peer_alignment_signals(
        q_sketches, q_sketch_norms, rff_sketches, client_has_data
    )
    raw_matrix[6, :] = label_align
    raw_matrix[13, :] = feat_mmd

    # Signal #16: Pre-SGD normalized CE loss on broadcast global model w_{t-1}
    for k in range(k_clients):
        if pre_update_losses is not None and k < len(pre_update_losses):
            raw_matrix[15, k] = float(min(max(float(pre_update_losses[k]) / ln_c, 0.0), 2.0))
        elif model is not None:
            imgs_k, lbls_k = client_splits[k]
            raw_matrix[15, k] = compute_pre_update_loss_signal(
                model=model,
                imgs=imgs_k,
                lbls=lbls_k,
                device=exec_device,
                num_classes=c_total,
                batch_size=int(loss_batch_size),
                norm_mean=loss_norm_mean,
                norm_std=loss_norm_std,
            )
        else:
            raw_matrix[15, k] = 1.0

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
    transform_name: str = "identity",
    seed: int = 42,
    num_partitions: int = 10,
    alpha: float = 0.3,
    test_size: float = 0.2,
    subsample_ratio: float = 1.0,
    num_classes: int = 10,
    dataset_name: str = "cifar10",
    device: torch.device | str | None = None,
    public_rff_seed: int = PUBLIC_RFF_SEED,
    client_sketch_seed: int | None = None,
    knn_k: int = 5,
    max_knn_samples: int = 1000,
    round_digits: int = 6,
    summary_digits: int = 4,
    include_diagnostics: bool = False,
    model: torch.nn.Module | None = None,
    pre_update_losses: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Build `(partition_name, transform_name, seed)` train splits and extract 16 privacy-safe signals."""
    splits = build_client_train_splits(
        partition_name=partition_name,
        transform_name=transform_name,
        seed=int(seed),
        num_partitions=int(num_partitions),
        alpha=float(alpha),
        test_size=float(test_size),
        subsample_ratio=float(subsample_ratio),
        dataset_name=dataset_name,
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
        model=model,
        pre_update_losses=pre_update_losses,
    )
    return {
        "sample_key": f"{dataset_name}__{partition_name}__{transform_name}__seed{int(seed)}",
        "dataset_name": dataset_name,
        "partition_name": partition_name,
        "transform_name": transform_name,
        "seed": int(seed),
        **extracted,
    }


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
    "compute_pre_update_loss_signal",
    "extract_client_signals_from_splits",
    "extract_sample_client_signals",
    "get_signal_catalog_dicts",
    "summarize_client_signals",
]
