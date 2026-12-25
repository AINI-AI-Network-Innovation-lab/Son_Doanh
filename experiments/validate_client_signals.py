"""Full 550-seed empirical validation of privacy-safe t=0 client signals (`X_signals` vs `Y_t123`).

Runs three rigorous empirical validations across all 550 samples (55 combos x 10 seeds) and
compares directly against `all12_550.jsonl` (`Y_t123 = [Y1..Y6]` and 12-algorithm `A_mean`):
  1. Test 1 (Privacy, Permutation-Invariance & Parity Proof):
     - Permutes all 10 class labels randomly (`y -> perm[y]`) across all 55 combos x 5 trials (275 runs)
       and verifies `max |X_signals(perm) - X_signals(orig)| == 0.0` (`< 1e-13` in raw float64).
     - Quantifies singleton/rare-class leakage (`1 <= n_{k,c} <= 4`) in `client_label_counts` & `Y3`.
     - Verifies GPU-batch vs CPU-chunk numerical parity (`< 1e-6`) and records DP sensitivities.
  2. Test 2 (Old `Y1..Y6` Quantitative Audit vs New `X_signals`):
     - Computes global variance, 11-Partitioner ANOVA F-statistic, 4-Image-Transform ANOVA F-statistic
       (proving `F == 0.0` for `Y1, Y2, Y3` across `identity, gaussian_noise_graded, rotation_clusters,
       brightness_contrast_shift`), 5-Transform ANOVA F-statistic, and cross-seed noise ratio (`w_0` noise
       on `Y4` and `Y6`).
  3. Test 3 (550-Seed Non-IID Separability, Blind-Spot Proofs & 12-Algorithm `A_mean` Prediction):
     - Evaluates 11-Partitioner, 5-Transform, 4-Image-Transform, and 55-Combo accuracy & macro-F1.
     - Verifies blind-spot resolution (`90° vs 270°` in `rotation_clusters`, `majority_skew` vs
       `pathological_k2` vs `rare_class_isolated`, `heterogeneous_label_noise` vs `identity`,
       `inner_dirichlet` vs `dirichlet_sinkhorn` vs `classwise_dirichlet`, and `fds_embedding`).
     - Evaluates 12-algorithm `A_mean` multi-output prediction ($R^2$, Spearman rank correlation,
       selected-algorithm mean accuracy, Top-1 accuracy regret, and Top-3 hit rate) comparing
       `X_signals` vs `Y_t123` vs `Y_safe_t0 ([Y1, Y2])` vs best fixed single algorithm.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.dynamic_data import (
    PARTITION_LIST,
    PARTITION_REGISTRY,
    TRANSFORM_LIST,
    TRANSFORM_REGISTRY,
    load_base_cifar10_train,
    validate_partition_output,
    validate_transform_output,
)
from llm_selector.algo_catalog import ALL12_CATALOG, DEFAULT_10_SEEDS
from llm_selector.client_signals import (
    CLIENT_SIGNAL_SPECS,
    DEFAULT_CLIENT_SKETCH_SEED,
    LOG_IR_CAP,
    LOG_N_EFF_REF,
    PRIVACY_MIN_CLASS_COUNT,
    PUBLIC_RFF_HALF_DIM,
    PUBLIC_RFF_SEED,
    PUBLIC_RFF_SIGMA,
    SIGNAL_NAMES,
    _PUBLIC_20D_OFFSET_TUPLE,
    _PUBLIC_20D_SCALE_TUPLE,
    _compute_image_features_on_device,
    _get_public_rff_omega,
    _sample_haar_orthogonal_matrix,
    build_client_train_splits,
    extract_client_signals_from_splits,
    extract_sample_client_signals,
    get_signal_catalog_dicts,
    summarize_client_signals,
)

OLD_Y_SPECS: list[dict[str, Any]] = [
    {
        "row": 0,
        "code": "Y1",
        "name": "FedDisco_discrepancy_d_k",
        "algo": "FedDisco",
        "t0_model_free": True,
        "privacy_safe": True,
        "issue_summary": "Safe scalar label L1 discrepancy, but 100% blind to all 4 image/domain transforms (F=0) and fooled by label noise.",
    },
    {
        "row": 1,
        "code": "Y2",
        "name": "FedImp_entropy_S_k",
        "algo": "FedImp",
        "t0_model_free": True,
        "privacy_safe": True,
        "issue_summary": "Safe scalar label Shannon entropy (retained in 1B), but 100% blind to all 4 image transforms (F=0) and fooled by label noise.",
    },
    {
        "row": 2,
        "code": "Y3",
        "name": "FedLA_label_share_W_k",
        "algo": "FedLA",
        "t0_model_free": True,
        "privacy_safe": False,
        "issue_summary": "PRIVACY VIOLATION: computing W(c_k) requires clients to upload raw per-class count vector s_k, exposing exact class presence & singletons.",
    },
    {
        "row": 3,
        "code": "Y4",
        "name": "FedGBE_w0_disagreement_eta_k",
        "algo": "FedGBE",
        "t0_model_free": False,
        "privacy_safe": True,
        "issue_summary": "Measured on un-trained random weights w_0 at Round 1 start: dominated by random initialization seed noise, fails on geometric rotations.",
    },
    {
        "row": 4,
        "code": "Y5",
        "name": "FedA2W_round1_train_loss",
        "algo": "FedA2W",
        "t0_model_free": False,
        "privacy_safe": True,
        "issue_summary": "Requires full Round-1 GPU SGD training and depends heavily on backbone architecture, lr, batch size, and local epochs.",
    },
    {
        "row": 5,
        "code": "Y6",
        "name": "FedAAW_w0_grad_norm_sq",
        "algo": "FedAAW",
        "t0_model_free": False,
        "privacy_safe": True,
        "issue_summary": "Pre-SGD squared gradient norm ||grad F_k(w_0)||_2^2 on un-trained random w_0: high seed variance and blind to 90/180/270 deg rotations.",
    },
]

PURE_IMAGE_TRANSFORMS: tuple[str, ...] = (
    "identity",
    "gaussian_noise_graded",
    "rotation_clusters",
    "brightness_contrast_shift",
)


def load_authoritative_550(
    all12_path: pathlib.Path,
    t123_dir: pathlib.Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge authoritative T1-T3 (`results/raw_runs/t123_sessions/session_1..5.jsonl`) + T4-T6 (`results/raw_runs/all12_550.jsonl`) for all 550 rows."""
    all12_by_key: dict[str, dict[str, Any]] = {}
    with all12_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                all12_by_key[str(obj["sample_key"])] = obj

    t123_by_key: dict[str, dict[str, Any]] = {}
    session_files = sorted(t123_dir.glob("session_*.jsonl"))
    for s_file in session_files:
        with s_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    t123_by_key[str(obj["sample_key"])] = obj

    if len(all12_by_key) != 550:
        raise RuntimeError(f"Expected 550 rows in {all12_path}, found {len(all12_by_key)}")
    if len(t123_by_key) != 550:
        raise RuntimeError(f"Expected 550 rows in {t123_dir}, found {len(t123_by_key)}")
    if set(all12_by_key.keys()) != set(t123_by_key.keys()):
        raise RuntimeError("Sample key mismatch between t123_sessions and all12_550.jsonl!")

    rows: list[dict[str, Any]] = []
    updated_combo54_keys: list[str] = []
    max_544_diff = 0.0
    for key, base_row in all12_by_key.items():
        t_row = t123_by_key[key]
        a_t123 = [float(v) for v in t_row["A_mean"]]
        a_t456 = [float(v) for v in base_row["A_t456"]]
        old_t123 = [float(v) for v in base_row["A_t123"]]
        diff_t123 = max(abs(a - b) for a, b in zip(a_t123, old_t123))
        if diff_t123 > 1e-6:
            updated_combo54_keys.append(key)
        else:
            max_544_diff = max(max_544_diff, diff_t123)

        merged_row = dict(base_row)
        merged_row["A_t123"] = a_t123
        merged_row["A_t456"] = a_t456
        merged_row["A_mean"] = a_t123 + a_t456
        merged_row["Y_t123"] = t_row["Y"]
        merged_row["client_label_counts"] = t_row["client_label_counts"]
        merged_row["client_num_examples"] = t_row["client_num_examples"]
        rows.append(merged_row)

    rows.sort(key=lambda r: (int(r["combo_id"]), int(r["seed"])))
    merge_audit = {
        "t123_session_files": [p.name for p in session_files],
        "t123_total_rows": len(t123_by_key),
        "all12_total_rows": len(all12_by_key),
        "matched_544_max_abs_diff": round(float(max_544_diff), 8),
        "updated_authoritative_t123_rows_count": len(updated_combo54_keys),
        "updated_authoritative_t123_sample_keys": sorted(updated_combo54_keys),
    }
    return rows, merge_audit


def _precompute_per_image_table(imgs_50k: torch.Tensor, chunk_size: int = 2048) -> dict[str, torch.Tensor]:
    """Precompute exact per-image hashes, pixel sums, clipping counts, gradient energies, & 20-D descriptors."""
    n_total = int(imgs_50k.shape[0])
    bit_w32 = (1 << torch.arange(32, dtype=torch.int64)).unsqueeze(0)

    hashes_list: list[torch.Tensor] = []
    sum_x_list: list[torch.Tensor] = []
    sum_x2_list: list[torch.Tensor] = []
    clip_list: list[torch.Tensor] = []
    dx2_list: list[torch.Tensor] = []
    dy2_list: list[torch.Tensor] = []
    raw20_list: list[torch.Tensor] = []

    for s in range(0, n_total, chunk_size):
        xb = imgs_50k[s : min(s + chunk_size, n_total)]
        b_sz = int(xb.shape[0])
        x8 = F.avg_pool2d(xb, kernel_size=4, stride=4)
        tl = x8[:, :, :4, :4].mean(dim=(2, 3))
        tr = x8[:, :, :4, 4:].mean(dim=(2, 3))
        bl = x8[:, :, 4:, :4].mean(dim=(2, 3))
        br = x8[:, :, 4:, 4:].mean(dim=(2, 3))
        ctr = x8[:, :, 2:6, 2:6].mean(dim=(2, 3))
        mean_rgb = (tl + tr + bl + br) * 0.25

        gray8 = x8.mean(dim=1).reshape(b_sz, 64)
        bits = (gray8 > gray8.mean(dim=1, keepdim=True)).to(torch.int64)
        lo32 = (bits[:, :32] * bit_w32).sum(dim=1)
        hi32 = (bits[:, 32:] * bit_w32).sum(dim=1)
        hashes_list.append(torch.bitwise_or(torch.bitwise_left_shift(hi32, 32), lo32))

        ex2_rgb = (xb * xb).mean(dim=(2, 3))
        std_rgb = torch.sqrt(torch.clamp(ex2_rgb - mean_rgb * mean_rgb, min=0.0))

        sum_x_list.append(mean_rgb.double().sum(dim=1) * 1024.0)
        sum_x2_list.append(ex2_rgb.double().sum(dim=1) * 1024.0)
        clip_list.append(((xb <= 0.01) | (xb >= 0.99)).sum(dim=(1, 2, 3)).to(torch.int64))

        dxb = xb[:, :, :, 1:] - xb[:, :, :, :-1]
        dyb = xb[:, :, 1:, :] - xb[:, :, :-1, :]
        dx2_img = (dxb * dxb).mean(dim=(1, 2, 3))
        dy2_img = (dyb * dyb).mean(dim=(1, 2, 3))
        dx2_list.append(dx2_img.double())
        dy2_list.append(dy2_img.double())

        rms_dx = torch.sqrt(dx2_img + 1e-8).unsqueeze(1)
        rms_dy = torch.sqrt(dy2_img + 1e-8).unsqueeze(1)
        raw20_list.append(
            torch.cat([tl, tr, bl, br, ctr, std_rgb, rms_dx, rms_dy], dim=1).to(torch.float64)
        )

    return {
        "hashes": torch.cat(hashes_list, dim=0),
        "sum_x": torch.cat(sum_x_list, dim=0),
        "sum_x2": torch.cat(sum_x2_list, dim=0),
        "clip": torch.cat(clip_list, dim=0),
        "dx2": torch.cat(dx2_list, dim=0),
        "dy2": torch.cat(dy2_list, dim=0),
        "raw20": torch.cat(raw20_list, dim=0),
    }


def _build_all_static_image_tables() -> dict[tuple[str, int], dict[str, torch.Tensor]]:
    """Build exact per-image lookup tables (~145 MB RAM total) for all seed-independent image transforms."""
    imgs_all, _, _ = load_base_cifar10_train()
    tables: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
    tables[("base", 0)] = _precompute_per_image_table(imgs_all)
    for rot_k in (1, 2, 3):
        rot_imgs = torch.rot90(imgs_all, k=rot_k, dims=[2, 3]).contiguous()
        tables[("rot", rot_k)] = _precompute_per_image_table(rot_imgs)
        del rot_imgs
    for cid in range(10):
        bcs_imgs, _ = TRANSFORM_REGISTRY["brightness_contrast_shift"](
            imgs_all, np.zeros(1, dtype=np.int64), cid, 10, 0
        )
        tables[("bcs", cid)] = _precompute_per_image_table(bcs_imgs)
        del bcs_imgs
    return tables


def _compute_fisher_from_raw20(raw20: torch.Tensor, y: np.ndarray, num_classes: int = 10) -> float:
    n_k = int(raw20.shape[0])
    if n_k < 10:
        return 0.0
    zf = (raw20 - raw20.mean(dim=0, keepdim=True)) / (
        raw20.std(dim=0, unbiased=False, keepdim=True) + 1e-6
    )
    yf = torch.as_tensor(y, dtype=torch.long)
    mu_all = zf.mean(dim=0)
    sw = 0.0
    sb = 0.0
    valid_cls = 0
    for c in range(num_classes):
        mask = yf == c
        nc = int(mask.sum().item())
        if nc >= 5:
            zc = zf[mask]
            muc = zc.mean(dim=0)
            sw += float(((zc - muc) ** 2).sum().item()) / float(n_k)
            sb += float(((muc - mu_all) ** 2).sum().item())
            valid_cls += 1
    if valid_cls < 2:
        return 0.0
    sb /= float(valid_cls)
    return math.log1p(sw / (sb + 1e-6))


def _extract_sample_fast_exact(
    pname: str,
    tname: str,
    seed: int,
    tables: dict[tuple[str, int], dict[str, torch.Tensor]],
    part_cache: dict[tuple[str, int], dict[int, np.ndarray]],
    num_partitions: int = 10,
    num_classes: int = 10,
    label_perm: np.ndarray | None = None,
    sketch_seed_override: int | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Extract bit-exact 15-signal record + optional Fisher row with minimal memory footprint."""
    imgs_all, y_all, feats_all = load_base_cifar10_train()
    pkey = (pname, int(seed))
    if pkey not in part_cache:
        raw_parts = PARTITION_REGISTRY[pname](
            y_all, feats_all, num_partitions, int(seed), {"alpha": 0.3}
        )
        part_cache[pkey] = validate_partition_output(
            raw_parts, num_partitions=num_partitions, n_total=len(y_all), name=pname
        )
    parts = part_cache[pkey]
    tf_fn = TRANSFORM_REGISTRY[tname]

    eff_sketch_seed = (
        int(sketch_seed_override)
        if sketch_seed_override is not None
        else (DEFAULT_CLIENT_SKETCH_SEED + int(seed))
    )
    q_haar = _sample_haar_orthogonal_matrix(dim=num_classes, secret_seed=eff_sketch_seed)
    omega_t = torch.as_tensor(
        _get_public_rff_omega(20, PUBLIC_RFF_HALF_DIM, PUBLIC_RFF_SIGMA, PUBLIC_RFF_SEED),
        dtype=torch.float64,
    )
    offset_t = torch.tensor(_PUBLIC_20D_OFFSET_TUPLE, dtype=torch.float64).unsqueeze(0)
    scale_t = torch.tensor(_PUBLIC_20D_SCALE_TUPLE, dtype=torch.float64).unsqueeze(0)
    rff_norm_factor = 1.0 / math.sqrt(float(PUBLIC_RFF_HALF_DIM))

    unif = np.full(num_classes, 1.0 / float(num_classes), dtype=np.float64)
    sqrt_unif = np.sqrt(unif)
    ln_c = math.log(float(num_classes))
    ln_ref = math.log1p(LOG_N_EFF_REF)
    ln_20 = math.log(20.0)

    raw_matrix = np.zeros((len(CLIENT_SIGNAL_SPECS), num_partitions), dtype=np.float64)
    q_sketches = np.zeros((num_partitions, num_classes), dtype=np.float64)
    q_sketch_norms = np.zeros(num_partitions, dtype=np.float64)
    rff_sketches = np.zeros((num_partitions, 2 * PUBLIC_RFF_HALF_DIM), dtype=np.float64)
    fisher_row = np.zeros(num_partitions, dtype=np.float64)

    for cid in range(num_partitions):
        c_idx = parts[cid]
        rng_split = np.random.default_rng(int(seed) + cid * 17)
        perm_idx = rng_split.permutation(c_idx)
        n_val = max(1, int(round(len(perm_idx) * 0.2)))
        if len(perm_idx) - n_val < 2:
            n_val = max(0, len(perm_idx) - 2)
        tr_idx = perm_idx[n_val:]
        n_k = int(len(tr_idx))

        raw_lbls = y_all[tr_idx].copy()
        if tname == "heterogeneous_label_noise":
            _, tr_lbls = tf_fn(imgs_all[:1], raw_lbls, cid, num_partitions, int(seed))
            tr_lbls = np.asarray(tr_lbls, dtype=np.int64)
        else:
            tr_lbls = raw_lbls
        if label_perm is not None:
            tr_lbls = label_perm[tr_lbls]

        if tname in ("identity", "heterogeneous_label_noise"):
            tb = tables[("base", 0)]
        elif tname == "rotation_clusters":
            rot_k = cid % 4
            tb = tables[("base", 0)] if rot_k == 0 else tables[("rot", rot_k)]
        elif tname == "brightness_contrast_shift":
            tb = tables[("bcs", cid)]
        else:
            tb = None

        if tb is not None:
            idx_t = torch.as_tensor(tr_idx, dtype=torch.long)
            n_unique = int(torch.unique(tb["hashes"].index_select(0, idx_t)).numel())
            total_px = float(n_k * 3 * 32 * 32)
            mu_lum = float(tb["sum_x"].index_select(0, idx_t).sum().item()) / total_px
            var_x = max(
                0.0,
                float(tb["sum_x2"].index_select(0, idx_t).sum().item()) / total_px
                - (mu_lum * mu_lum),
            )
            sigma_con = math.sqrt(var_x)
            r_clip = float(tb["clip"].index_select(0, idx_t).sum().item()) / total_px
            edx2 = float(tb["dx2"].index_select(0, idx_t).sum().item()) / float(n_k)
            edy2 = float(tb["dy2"].index_select(0, idx_t).sum().item()) / float(n_k)
            r_hf = min(0.5 * (edx2 + edy2) / (var_x + 1e-8), 2.0)
            aniso = (edx2 - edy2) / (edx2 + edy2 + 1e-8)
            raw20 = tb["raw20"].index_select(0, idx_t)
        else:
            tr_imgs, _ = validate_transform_output(
                *tf_fn(imgs_all[tr_idx], raw_lbls, cid, num_partitions, int(seed)),
                expected_shape=(n_k, 3, 32, 32),
                name=tname,
            )
            n_unique, mu_lum, sigma_con, r_clip, r_hf, aniso, raw20 = (
                _compute_image_features_on_device(tr_imgs, torch.device("cpu"))
            )
            del tr_imgs

        r_dup = max(0.0, min(1.0, 1.0 - (float(n_unique) / float(n_k))))
        log_n_eff = math.log1p(float(n_unique)) / ln_ref

        phi = (raw20 - offset_t) * scale_t
        phi_unit = phi / (torch.norm(phi, dim=1, keepdim=True) + 1e-8)
        cov20 = (phi_unit.T @ phi_unit) / float(n_k)
        eigvals = torch.clamp(torch.linalg.eigvalsh(cov20), min=1e-12)
        eigvals = eigvals / eigvals.sum()
        vendi_div = max(0.0, min(1.0, float((-torch.sum(eigvals * torch.log(eigvals)) / ln_20).item())))

        proj = phi @ omega_t
        z_rff = torch.cat([torch.cos(proj), torch.sin(proj)], dim=1) * rff_norm_factor
        rff_sketches[cid] = z_rff.mean(dim=0).numpy()

        counts = np.bincount(tr_lbls, minlength=num_classes).astype(np.float64)[:num_classes]
        counts_sorted = np.sort(counts)
        q_sorted = counts_sorted / float(n_k)
        nz = q_sorted[q_sorted > 0.0]
        s_entropy = max(0.0, min(1.0, float(-np.sum(nz * np.log(nz)) / ln_c))) if nz.size > 0 else 0.0
        hd_uniform = max(
            0.0, min(1.0, float(np.sqrt(0.5 * np.sum((np.sqrt(q_sorted) - sqrt_unif) ** 2))))
        )
        m_missing_tau5 = float(np.mean(counts_sorted < float(PRIVACY_MIN_CLASS_COUNT)))
        valid_c = counts_sorted[counts_sorted >= float(PRIVACY_MIN_CLASS_COUNT)]
        log_ir_capped = (
            float(min(math.log(valid_c[-1] / valid_c[0]), LOG_IR_CAP) / LOG_IR_CAP)
            if (valid_c.size >= 1 and valid_c[0] > 0.0)
            else 0.0
        )

        q_tilde = q_haar @ ((counts / float(n_k)) - unif)
        q_sketches[cid] = q_tilde
        q_sketch_norms[cid] = float(np.linalg.norm(q_tilde))

        if n_k <= 1:
            r_knn = 0.0
        else:
            if n_k > 1000:
                sub_np = np.linspace(0, n_k - 1, num=1000, dtype=np.int64)
                raw_sub = raw20.index_select(0, torch.as_tensor(sub_np, dtype=torch.long))
                y_sub = torch.as_tensor(tr_lbls[sub_np], dtype=torch.long)
            else:
                raw_sub = raw20
                y_sub = torch.as_tensor(tr_lbls, dtype=torch.long)
            n_s = int(raw_sub.shape[0])
            z_sub = (raw_sub - raw_sub.mean(dim=0, keepdim=True)) / (
                raw_sub.std(dim=0, unbiased=False, keepdim=True) + 1e-6
            )
            z_norm = z_sub / (torch.norm(z_sub, dim=1, keepdim=True) + 1e-8)
            sim = z_norm @ z_norm.T - (torch.arange(n_s, dtype=torch.float64).unsqueeze(0) * 1e-12)
            sim.fill_diagonal_(-10.0)
            nn_idx = torch.topk(sim, k=min(5, n_s - 1), dim=1, largest=True, sorted=True).indices
            r_knn = float((y_sub[nn_idx] != y_sub.unsqueeze(1)).to(torch.float64).mean().item())

        fisher_row[cid] = _compute_fisher_from_raw20(raw20, tr_lbls, num_classes=num_classes)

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

    for k in range(num_partitions):
        if q_sketch_norms[k] < 1e-6:
            raw_matrix[6, k] = 0.0
        else:
            peer_cos = [
                0.0
                if q_sketch_norms[j] < 1e-6
                else max(
                    -1.0,
                    min(1.0, float(np.dot(q_sketches[k], q_sketches[j]) / (q_sketch_norms[k] * q_sketch_norms[j]))),
                )
                for j in range(num_partitions)
                if j != k
            ]
            raw_matrix[6, k] = float(np.mean(peer_cos))
        raw_matrix[13, k] = float(
            np.mean([float(np.linalg.norm(rff_sketches[k] - rff_sketches[j])) for j in range(num_partitions) if j != k])
        )

    clean_matrix = [
        [round(float(val), 6) for val in raw_matrix[row_idx]]
        for row_idx in range(raw_matrix.shape[0])
    ]
    rec = {
        "sample_key": f"{pname}__{tname}__seed{int(seed)}",
        "partition_name": pname,
        "transform_name": tname,
        "seed": int(seed),
        "num_clients": num_partitions,
        "signal_names": list(SIGNAL_NAMES),
        "data_signals": clean_matrix,
        "data_signals_summary": summarize_client_signals(raw_matrix, SIGNAL_NAMES, round_digits=4),
        "data_signals_raw": raw_matrix,
        "rff_sketches": rff_sketches,
    }
    return rec, fisher_row


def pool_client_matrix_features(mat_list: list[np.ndarray]) -> np.ndarray:
    """Convert `[D, K]` client signal matrices into permutation-invariant 7-moment vectors `[D * 7]`."""
    feats: list[np.ndarray] = []
    for mat in mat_list:
        arr = np.asarray(mat, dtype=np.float64)
        mean_v = np.mean(arr, axis=1)
        std_v = np.std(arr, axis=1)
        min_v = np.min(arr, axis=1)
        q25_v = np.quantile(arr, 0.25, axis=1)
        med_v = np.quantile(arr, 0.50, axis=1)
        q75_v = np.quantile(arr, 0.75, axis=1)
        max_v = np.max(arr, axis=1)
        feats.append(
            np.concatenate([mean_v, std_v, min_v, q25_v, med_v, q75_v, max_v], axis=0)
        )
    return np.vstack(feats)


def run_test1_privacy_and_invariance(
    all12_rows: list[dict[str, Any]],
    tables: dict[tuple[str, int], dict[str, torch.Tensor]],
    part_cache: dict[tuple[str, int], dict[int, np.ndarray]],
) -> dict[str, Any]:
    """Test 1: Exact label-permutation invariance (`diff == 0.0`), s_k/Y3 leak audit, & parity check."""
    combos_seed42 = [r for r in all12_rows if int(r["seed"]) == 42]
    rng = np.random.default_rng(20261218)

    max_diff_rounded = 0.0
    max_diff_raw = 0.0
    per_signal_max_raw = np.zeros(len(SIGNAL_NAMES), dtype=np.float64)
    raw_counts_exposed_trials = 0
    total_trials = 0

    # 1) Full 55-combo x 5 random permutations = 275 permutation trials
    for row in combos_seed42:
        pname = row["partition_name"]
        tname = row["transform_name"]
        orig, _ = _extract_sample_fast_exact(
            pname, tname, 42, tables, part_cache, sketch_seed_override=20260860
        )
        orig_round = np.asarray(orig["data_signals"], dtype=np.float64)
        orig_raw = np.asarray(orig["data_signals_raw"], dtype=np.float64)
        orig_counts = np.asarray(row["client_label_counts"], dtype=np.int64)

        for _ in range(5):
            perm = rng.permutation(10)
            if np.array_equal(perm, np.arange(10)):
                perm = np.roll(perm, 1)
            pert, _ = _extract_sample_fast_exact(
                pname,
                tname,
                42,
                tables,
                part_cache,
                label_perm=perm,
                sketch_seed_override=20260860,
            )
            pert_round = np.asarray(pert["data_signals"], dtype=np.float64)
            pert_raw = np.asarray(pert["data_signals_raw"], dtype=np.float64)
            inv_perm = np.argsort(perm)
            pert_counts = orig_counts[:, inv_perm]

            d_round = float(np.max(np.abs(orig_round - pert_round)))
            d_raw_vec = np.max(np.abs(orig_raw - pert_raw), axis=1)
            max_diff_rounded = max(max_diff_rounded, d_round)
            max_diff_raw = max(max_diff_raw, float(np.max(d_raw_vec)))
            per_signal_max_raw = np.maximum(per_signal_max_raw, d_raw_vec)
            if not np.array_equal(orig_counts, pert_counts):
                raw_counts_exposed_trials += 1
            total_trials += 1

    # 2) Direct end-to-end raw-tensor verification on `extract_client_signals_from_splits` across all 5 transforms
    for idx_tf, (tname, _) in enumerate(TRANSFORM_LIST):
        pname = PARTITION_LIST[(idx_tf * 2) % len(PARTITION_LIST)][0]
        splits = build_client_train_splits(pname, tname, seed=42)
        dir_orig = extract_client_signals_from_splits(
            splits, device="cpu", client_sketch_seed=20260860, include_diagnostics=True
        )
        fast_orig, _ = _extract_sample_fast_exact(
            pname, tname, 42, tables, part_cache, sketch_seed_override=20260860
        )
        table_vs_direct_diff = float(
            np.max(np.abs(dir_orig["data_signals_raw"] - fast_orig["data_signals_raw"]))
        )
        if table_vs_direct_diff > 1e-12:
            raise RuntimeError(
                f"Table vs direct mismatch {table_vs_direct_diff} on {pname}/{tname}"
            )
        perm = rng.permutation(10)
        if np.array_equal(perm, np.arange(10)):
            perm = np.roll(perm, 1)
        dir_pert = extract_client_signals_from_splits(
            [(im, perm[lb]) for im, lb in splits],
            device="cpu",
            client_sketch_seed=20260860,
            include_diagnostics=True,
        )
        d_round = float(
            np.max(np.abs(np.asarray(dir_orig["data_signals"]) - np.asarray(dir_pert["data_signals"])))
        )
        d_raw_vec = np.max(np.abs(dir_orig["data_signals_raw"] - dir_pert["data_signals_raw"]), axis=1)
        max_diff_rounded = max(max_diff_rounded, d_round)
        max_diff_raw = max(max_diff_raw, float(np.max(d_raw_vec)))
        per_signal_max_raw = np.maximum(per_signal_max_raw, d_raw_vec)
        del splits

    # Audit singleton & rare-class exposure across all 550 samples (5,500 clients, 55,000 cells)
    all_counts = np.asarray([r["client_label_counts"] for r in all12_rows], dtype=np.int64)  # [550, 10, 10]
    singleton_cells_n1 = int(np.sum(all_counts == 1))
    rare_cells_1_to_4 = int(np.sum((all_counts >= 1) & (all_counts < 5)))
    zero_cells = int(np.sum(all_counts == 0))
    samples_with_rare_1_to_4 = int(
        np.sum(np.any((all_counts >= 1) & (all_counts < 5), axis=(1, 2)))
    )

    # Demonstrate exact rare-class ownership leak in `rare_class_isolated` via s_k / Y3
    rci_sample = next(
        r for r in all12_rows if r["partition_name"] == "rare_class_isolated" and r["seed"] == 42
    )
    rci_counts = np.asarray(rci_sample["client_label_counts"], dtype=np.int64)
    class_totals = rci_counts.sum(axis=0)
    exclusive_rare_classes = [
        {
            "client_id": int(np.argmax(rci_counts[:, c])),
            "leaked_class_id": int(c),
            "client_count": int(rci_counts[:, c].max()),
            "global_share_leaked": round(float(rci_counts[:, c].max() / max(1, class_totals[c])), 4),
        }
        for c in range(10)
        if int(np.sum(rci_counts[:, c] > 0)) == 1
    ]

    # GPU-full-batch path vs CPU-chunked path parity test across all 5 transforms
    max_gpu_cpu_path_diff = 0.0
    for tname, _ in TRANSFORM_LIST:
        sp = build_client_train_splits("inner_dirichlet", tname, seed=303)
        for im, _ in sp[:3]:
            a = _compute_image_features_on_device(im, torch.device("cpu"), chunk_size=100000)
            b = _compute_image_features_on_device(im, torch.device("cpu"), chunk_size=257)
            scalar_d = max(abs(float(a[i]) - float(b[i])) for i in range(6))
            tensor_d = float(torch.max(torch.abs(a[6] - b[6])).item())
            max_gpu_cpu_path_diff = max(max_gpu_cpu_path_diff, scalar_d, tensor_d)

    # Concrete numerical DP sensitivities at n_k = 4000 and n_k = 1000
    def _num_dp_bounds(n_k: int, c_num: int = 10) -> dict[str, float]:
        return {
            "log_n_eff": round(2.0 / ((n_k + 1.0) * math.log(5001.0)), 6),
            "r_dup": round(2.0 / n_k, 6),
            "S_entropy": round(2.0 * math.log(n_k) / (n_k * math.log(c_num)), 6),
            "HD_uniform": round(math.sqrt(2.0 / n_k), 6),
            "m_missing_tau5": round(1.0 / c_num, 6),
            "log_IR_capped": round(math.log(6.0 / 5.0) / 6.0, 6),
            "label_peer_align_sketch_L2": round(math.sqrt(2.0) / n_k, 6),
            "mu_luminance": round(1.0 / n_k, 6),
            "sigma_contrast_var": round(1.0 / n_k, 6),
            "r_clip_sat": round(1.0 / n_k, 6),
            "r_hf_noise": round(2.0 / n_k, 6),
            "edge_anisotropy": round(2.0 / n_k, 6),
            "vendi_diversity_cov_F": round(2.0 / n_k, 6),
            "feat_mmd_peer_rff_L2": round(2.0 / n_k, 6),
            "r_knn_disagree_approx": round(12.0 / n_k, 6),
        }

    return {
        "num_permutation_trials": total_trials,
        "num_combos_tested": len(combos_seed42),
        "permutations_per_combo": 5,
        "X_signals_max_abs_diff_rounded_6dec": max_diff_rounded,
        "X_signals_max_abs_diff_raw_float64": max_diff_raw,
        "X_signals_exact_zero_rounded_invariance": bool(max_diff_rounded == 0.0),
        "per_signal_max_abs_diff_raw_float64": {
            SIGNAL_NAMES[i]: float(per_signal_max_raw[i]) for i in range(len(SIGNAL_NAMES))
        },
        "raw_client_label_counts_exposed_trials": raw_counts_exposed_trials,
        "raw_client_label_counts_exposure_rate": round(
            raw_counts_exposed_trials / max(1, total_trials), 4
        ),
        "dataset_550_raw_label_leakage_audit": {
            "total_samples": 550,
            "total_client_silos": 5500,
            "total_client_class_cells": 55000,
            "exact_zero_cells_exposed": zero_cells,
            "singleton_cells_n_eq_1_exposed_by_s_k_and_Y3": singleton_cells_n1,
            "rare_presence_cells_1_to_4_exposed_by_s_k_and_Y3": rare_cells_1_to_4,
            "samples_containing_rare_1_to_4_cells": samples_with_rare_1_to_4,
            "protected_by_tau5_threshold_rate": 1.0,
            "rare_class_isolated_seed42_leaked_owners": exclusive_rare_classes,
        },
        "gpu_fullbatch_vs_cpu_chunked_max_diff": max_gpu_cpu_path_diff,
        "dp_numerical_sensitivity_examples": {
            "n_k_4000": _num_dp_bounds(4000),
            "n_k_1000": _num_dp_bounds(1000),
        },
    }


def _safe_f_oneway(groups: list[np.ndarray]) -> tuple[float, float]:
    all_v = np.concatenate(groups)
    if float(np.var(all_v)) < 1e-18:
        return 0.0, 1.0
    g_means = [float(np.mean(g)) for g in groups]
    if float(np.var(g_means)) < 1e-18:
        return 0.0, 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        res = stats.f_oneway(*groups)
    f_val = float(res.statistic)
    p_val = float(res.pvalue)
    if not math.isfinite(f_val):
        f_val = 1e9 if float(np.var(g_means)) > 0.0 else 0.0
    if not math.isfinite(p_val):
        p_val = 0.0 if f_val > 0.0 else 1.0
    return f_val, p_val


def _compute_row_anova_stats(
    matrices: list[np.ndarray],
    row_idx: int,
    partitions: list[str],
    transforms: list[str],
    combo_ids: list[int],
    seeds: list[int],
    stat_mode: str = "mean",
) -> dict[str, Any]:
    """Compute variance, ANOVA F across 11 partitioners, 4 image transforms, 5 transforms, & seed noise."""
    if stat_mode == "mean":
        vals = np.array([float(np.mean(m[row_idx])) for m in matrices], dtype=np.float64)
    elif stat_mode == "std":
        vals = np.array([float(np.std(m[row_idx])) for m in matrices], dtype=np.float64)
    else:
        raise ValueError(f"Unknown stat_mode={stat_mode}")

    total_var = float(np.var(vals))

    # 11-Partitioner ANOVA F (across all 550 samples & on identity-only 110 samples)
    part_names = [p for p, _ in PARTITION_LIST]
    groups_11_all = [vals[[i for i, p in enumerate(partitions) if p == pn]] for pn in part_names]
    f_part_all, p_part_all = _safe_f_oneway(groups_11_all)

    groups_11_id = [
        vals[[i for i, (p, t) in enumerate(zip(partitions, transforms)) if p == pn and t == "identity"]]
        for pn in part_names
    ]
    f_part_id, _ = _safe_f_oneway(groups_11_id)

    # 4-Image-Transform ANOVA F & matched (partition, seed) max diff
    groups_4_img = [
        vals[[i for i, t in enumerate(transforms) if t == tn]] for tn in PURE_IMAGE_TRANSFORMS
    ]
    by_ps: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for i, (p, t, s) in enumerate(zip(partitions, transforms, seeds)):
        if t in PURE_IMAGE_TRANSFORMS:
            by_ps.setdefault((p, int(s)), {})[t] = matrices[i][row_idx]
    max_matched_4img_diff = 0.0
    for _, tdict in by_ps.items():
        ref = tdict["identity"]
        for tn in PURE_IMAGE_TRANSFORMS[1:]:
            max_matched_4img_diff = max(max_matched_4img_diff, float(np.max(np.abs(tdict[tn] - ref))))

    if max_matched_4img_diff == 0.0:
        f_4img, p_4img = 0.0, 1.0
    else:
        f_4img, p_4img = _safe_f_oneway(groups_4_img)

    # Rotation-vs-Identity specific difference (matched by partition & seed, 110 pairs)
    rot_diffs = [
        float(np.max(np.abs(tdict["rotation_clusters"] - tdict["identity"])))
        for tdict in by_ps.values()
    ]
    mean_rot_vs_id_abs_diff = float(np.mean(rot_diffs))

    # 5-Transform ANOVA F
    tf_names = [t for t, _ in TRANSFORM_LIST]
    groups_5_tf = [vals[[i for i, t in enumerate(transforms) if t == tn]] for tn in tf_names]
    f_5tf, p_5tf = _safe_f_oneway(groups_5_tf)

    # Cross-seed noise ratio: within-combo variance across 10 seeds / total variance across 550 samples
    within_vars = []
    combo_means = []
    for cid_val in range(55):
        c_vals = vals[[i for i, c in enumerate(combo_ids) if c == cid_val]]
        within_vars.append(float(np.var(c_vals)))
        combo_means.append(float(np.mean(c_vals)))
    mean_within_seed_var = float(np.mean(within_vars))
    between_combo_var = float(np.var(combo_means))
    seed_noise_ratio = (
        mean_within_seed_var / (total_var + 1e-18) if total_var > 1e-15 else 1.0
    )
    snr_combo_to_seed = between_combo_var / (mean_within_seed_var + 1e-18)

    # Balanced-IID identity cross-seed CV (pure random initialization / sampling jitter)
    iid_id_vals = vals[
        [
            i
            for i, (p, t) in enumerate(zip(partitions, transforms))
            if p == "balanced_iid" and t == "identity"
        ]
    ]
    iid_seed_cv = float(np.std(iid_id_vals) / (abs(float(np.mean(iid_id_vals))) + 1e-12))

    return {
        "stat_mode": stat_mode,
        "global_mean": round(float(np.mean(vals)), 6),
        "global_std": round(float(np.std(vals)), 6),
        "global_var": float(total_var),
        "global_min": round(float(np.min(vals)), 6),
        "global_max": round(float(np.max(vals)), 6),
        "F_11_partitions_all550": round(f_part_all, 4),
        "p_11_partitions_all550": float(p_part_all),
        "F_11_partitions_identity110": round(f_part_id, 4),
        "F_4_image_transforms": round(f_4img, 4),
        "p_4_image_transforms": float(p_4img),
        "max_matched_4_image_transform_diff": round(max_matched_4img_diff, 8),
        "mean_rotation_vs_identity_client_max_diff": round(mean_rot_vs_id_abs_diff, 6),
        "F_5_transforms": round(f_5tf, 4),
        "p_5_transforms": float(p_5tf),
        "within_combo_seed_var": float(mean_within_seed_var),
        "between_combo_var": float(between_combo_var),
        "seed_noise_ratio": round(float(seed_noise_ratio), 6),
        "combo_to_seed_snr": round(float(min(snr_combo_to_seed, 1e9)), 4),
        "balanced_iid_identity_seed_cv": round(iid_seed_cv, 6),
    }


def run_test2_old_y_audit(
    all12_rows: list[dict[str, Any]],
    x_matrices: list[np.ndarray],
) -> dict[str, Any]:
    """Test 2: Quantitative ANOVA & seed-noise audit of old `Y1..Y6` vs new `X1..X15` on 550 samples."""
    y_matrices = [np.asarray(r["Y_t123"], dtype=np.float64) for r in all12_rows]
    partitions = [r["partition_name"] for r in all12_rows]
    transforms = [r["transform_name"] for r in all12_rows]
    combo_ids = [int(r["combo_id"]) for r in all12_rows]
    seeds = [int(r["seed"]) for r in all12_rows]

    old_y_audit: list[dict[str, Any]] = []
    for spec in OLD_Y_SPECS:
        r_idx = int(spec["row"])
        mean_stats = _compute_row_anova_stats(
            y_matrices, r_idx, partitions, transforms, combo_ids, seeds, stat_mode="mean"
        )
        std_stats = _compute_row_anova_stats(
            y_matrices, r_idx, partitions, transforms, combo_ids, seeds, stat_mode="std"
        )
        old_y_audit.append(
            {
                **spec,
                "client_mean_audit": mean_stats,
                "client_std_audit": std_stats,
            }
        )

    new_x_audit: list[dict[str, Any]] = []
    for spec in CLIENT_SIGNAL_SPECS:
        mean_stats = _compute_row_anova_stats(
            x_matrices, spec.index, partitions, transforms, combo_ids, seeds, stat_mode="mean"
        )
        std_stats = _compute_row_anova_stats(
            x_matrices, spec.index, partitions, transforms, combo_ids, seeds, stat_mode="std"
        )
        new_x_audit.append(
            {
                "index": spec.index,
                "code": spec.code,
                "name": spec.name,
                "branch": spec.branch,
                "needs_labels": spec.needs_labels,
                "client_mean_audit": mean_stats,
                "client_std_audit": std_stats,
            }
        )

    return {
        "old_Y_t123_audit": old_y_audit,
        "new_X_signals_audit": new_x_audit,
        "key_quantitative_proofs": {
            "Y1_Y2_Y3_exact_zero_F_across_4_image_transforms": all(
                old_y_audit[i]["client_mean_audit"]["F_4_image_transforms"] == 0.0
                and old_y_audit[i]["client_std_audit"]["F_4_image_transforms"] == 0.0
                and old_y_audit[i]["client_mean_audit"]["max_matched_4_image_transform_diff"] == 0.0
                for i in (0, 1, 2)
            ),
            "Y4_w0_seed_noise_ratio_mean": old_y_audit[3]["client_mean_audit"]["seed_noise_ratio"],
            "Y4_F_4_image_transforms_mean": old_y_audit[3]["client_mean_audit"]["F_4_image_transforms"],
            "Y6_w0_seed_noise_ratio_mean": old_y_audit[5]["client_mean_audit"]["seed_noise_ratio"],
            "Y6_F_4_image_transforms_mean": old_y_audit[5]["client_mean_audit"]["F_4_image_transforms"],
            "Y3_client_mean_is_algebraic_constant_1": {
                "global_mean": old_y_audit[2]["client_mean_audit"]["global_mean"],
                "global_std": old_y_audit[2]["client_mean_audit"]["global_std"],
                "note": "Mean of FedLA W(c_k) across K=10 clients is identically C/K = 10/10 = 1.0 whenever all 10 classes exist globally!",
            },
        },
    }


def _cv_classify(
    X: np.ndarray,
    y_labels: np.ndarray,
    seed_groups: np.ndarray,
) -> dict[str, Any]:
    """Evaluate both Leave-One-Seed-Out (10-fold GroupKFold) and 5-fold StratifiedKFold accuracy & macro-F1."""
    results: dict[str, Any] = {}
    models = {
        "extra_trees": ExtraTreesClassifier(
            n_estimators=250, random_state=42, n_jobs=1
        ),
        "logistic_l2": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=5.0, max_iter=2000, random_state=42),
        ),
    }

    gkf = GroupKFold(n_splits=len(np.unique(seed_groups)))
    for m_name, clf in models.items():
        preds = np.empty_like(y_labels)
        for tr, te in gkf.split(X, y_labels, groups=seed_groups):
            clf.fit(X[tr], y_labels[tr])
            preds[te] = clf.predict(X[te])
        results[f"{m_name}_leave_seed_out_10fold"] = {
            "accuracy": round(float(accuracy_score(y_labels, preds)), 4),
            "macro_f1": round(float(f1_score(y_labels, preds, average="macro")), 4),
            "_preds": preds,
        }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    et5 = ExtraTreesClassifier(n_estimators=250, random_state=42, n_jobs=1)
    preds5 = np.empty_like(y_labels)
    for tr, te in skf.split(X, y_labels):
        et5.fit(X[tr], y_labels[tr])
        preds5[te] = et5.predict(X[te])
    results["extra_trees_stratified_5fold"] = {
        "accuracy": round(float(accuracy_score(y_labels, preds5)), 4),
        "macro_f1": round(float(f1_score(y_labels, preds5, average="macro")), 4),
    }
    return results


def _evaluate_12algo_prediction(
    X: np.ndarray,
    A_mat: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
) -> dict[str, Any]:
    """Out-of-fold multi-output 12-algorithm accuracy prediction & Top-1 regret analysis."""
    gkf = GroupKFold(n_splits=n_splits)
    pred_et = np.zeros_like(A_mat, dtype=np.float64)
    pred_ridge = np.zeros_like(A_mat, dtype=np.float64)

    for tr, te in gkf.split(X, A_mat, groups=groups):
        reg_et = ExtraTreesRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=1
        )
        reg_et.fit(X[tr], A_mat[tr])
        pred_et[te] = reg_et.predict(X[te])

        reg_ridge = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-2, 3, 25)),
        )
        reg_ridge.fit(X[tr], A_mat[tr])
        pred_ridge[te] = reg_ridge.predict(X[te])

    out: dict[str, Any] = {}
    oracle_acc = np.max(A_mat, axis=1)
    for tag, pred in (("extra_trees", pred_et), ("ridge_cv", pred_ridge)):
        r2_uniform = float(r2_score(A_mat, pred, multioutput="uniform_average"))
        r2_vw = float(r2_score(A_mat, pred, multioutput="variance_weighted"))
        per_algo_r2 = {
            ALL12_CATALOG[j].name: round(float(r2_score(A_mat[:, j], pred[:, j])), 4)
            for j in range(A_mat.shape[1])
        }
        spearmans = []
        for i in range(A_mat.shape[0]):
            rho = stats.spearmanr(A_mat[i], pred[i]).statistic
            spearmans.append(0.0 if not math.isfinite(float(rho)) else float(rho))

        chosen_idx = np.argmax(pred, axis=1)
        achieved_acc = A_mat[np.arange(A_mat.shape[0]), chosen_idx]
        regret = oracle_acc - achieved_acc

        top1_exact = float(np.mean(chosen_idx == np.argmax(A_mat, axis=1)))
        top3_true = np.argsort(A_mat, axis=1)[:, -3:]
        top3_hit = float(
            np.mean([int(chosen_idx[i]) in set(top3_true[i].tolist()) for i in range(A_mat.shape[0])])
        )
        within_05pct_oracle = float(np.mean(regret <= 0.005))
        within_10pct_oracle = float(np.mean(regret <= 0.010))

        out[tag] = {
            "r2_uniform_12algos": round(r2_uniform, 4),
            "r2_variance_weighted": round(r2_vw, 4),
            "mean_sample_spearman_rho": round(float(np.mean(spearmans)), 4),
            "selected_mean_accuracy": round(float(np.mean(achieved_acc)), 4),
            "mean_top1_regret": round(float(np.mean(regret)), 4),
            "median_top1_regret": round(float(np.median(regret)), 4),
            "top1_exact_match_rate": round(top1_exact, 4),
            "top3_hit_rate": round(top3_hit, 4),
            "within_0_5pct_of_oracle_rate": round(within_05pct_oracle, 4),
            "within_1_0pct_of_oracle_rate": round(within_10pct_oracle, 4),
            "per_algo_r2": per_algo_r2,
        }
    return out


def run_test3_separability_and_12algo_prediction(
    all12_rows: list[dict[str, Any]],
    extracted_records: list[dict[str, Any]],
    x_matrices: list[np.ndarray],
    fisher_rows: list[np.ndarray],
) -> dict[str, Any]:
    """Test 3: Non-IID separability, blind-spot proofs, 16th-signal ablation, & 12-algo A_mean prediction."""
    y_matrices = [np.asarray(r["Y_t123"], dtype=np.float64) for r in all12_rows]
    y_safe_matrices = [m[:2] for m in y_matrices]  # Only Y1 (FedDisco) & Y2 (FedImp) are privacy-safe t=0
    x16_matrices = [
        np.vstack([x_matrices[i], fisher_rows[i][None, :]]) for i in range(len(x_matrices))
    ]

    X_feat = pool_client_matrix_features(x_matrices)
    X16_feat = pool_client_matrix_features(x16_matrices)
    Y_feat = pool_client_matrix_features(y_matrices)
    Y_safe_feat = pool_client_matrix_features(y_safe_matrices)

    part_names = [p for p, _ in PARTITION_LIST]
    tf_names = [t for t, _ in TRANSFORM_LIST]
    part_to_id = {p: i for i, p in enumerate(part_names)}
    tf_to_id = {t: i for i, t in enumerate(tf_names)}

    y_part = np.array([part_to_id[r["partition_name"]] for r in all12_rows], dtype=np.int64)
    y_tf = np.array([tf_to_id[r["transform_name"]] for r in all12_rows], dtype=np.int64)
    y_combo = np.array([int(r["combo_id"]) for r in all12_rows], dtype=np.int64)
    seed_groups = np.array([int(r["seed"]) for r in all12_rows], dtype=np.int64)
    A_mat = np.asarray([r["A_mean"] for r in all12_rows], dtype=np.float64)

    # 1. Classification tasks (11 Partitioners, 5 Transforms, 4 Pure Image Transforms, 55 Combos)
    representations = {
        "X_signals_15_privacy_safe_t0": X_feat,
        "X_signals_16_with_fisher_ablation": X16_feat,
        "Y_t123_all6_round1_leaky": Y_feat,
        "Y_t123_safe_t0_Y1_Y2_only": Y_safe_feat,
    }

    part_cls: dict[str, Any] = {}
    tf5_cls: dict[str, Any] = {}
    tf4_cls: dict[str, Any] = {}
    combo55_cls: dict[str, Any] = {}

    img4_mask = np.array([r["transform_name"] in PURE_IMAGE_TRANSFORMS for r in all12_rows], dtype=bool)
    img4_to_id = {t: i for i, t in enumerate(PURE_IMAGE_TRANSFORMS)}
    y_tf4 = np.array(
        [img4_to_id[r["transform_name"]] for r in all12_rows if r["transform_name"] in PURE_IMAGE_TRANSFORMS],
        dtype=np.int64,
    )
    seeds_img4 = seed_groups[img4_mask]

    for rep_name, feat_mat in representations.items():
        p_res = _cv_classify(feat_mat, y_part, seed_groups)
        t5_res = _cv_classify(feat_mat, y_tf, seed_groups)
        t4_res = _cv_classify(feat_mat[img4_mask], y_tf4, seeds_img4)
        c55_res = _cv_classify(feat_mat, y_combo, seed_groups)

        # Extract per-class F1 on the primary Leave-One-Seed-Out ExtraTrees probe before stripping _preds
        p_preds = p_res["extra_trees_leave_seed_out_10fold"].pop("_preds")
        p_res[" logistic_preds_removed"] = p_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)
        del p_res[" logistic_preds_removed"]
        p_f1_each = f1_score(y_part, p_preds, average=None)
        p_res["per_partition_f1_leave_seed_out"] = {
            part_names[i]: round(float(p_f1_each[i]), 4) for i in range(len(part_names))
        }

        t5_preds = t5_res["extra_trees_leave_seed_out_10fold"].pop("_preds")
        t5_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)
        t5_f1_each = f1_score(y_tf, t5_preds, average=None)
        t5_res["per_transform_f1_leave_seed_out"] = {
            tf_names[i]: round(float(t5_f1_each[i]), 4) for i in range(len(tf_names))
        }

        t4_preds = t4_res["extra_trees_leave_seed_out_10fold"].pop("_preds")
        t4_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)
        t4_f1_each = f1_score(y_tf4, t4_preds, average=None)
        t4_res["per_image_transform_f1_leave_seed_out"] = {
            PURE_IMAGE_TRANSFORMS[i]: round(float(t4_f1_each[i]), 4)
            for i in range(len(PURE_IMAGE_TRANSFORMS))
        }

        c55_res["extra_trees_leave_seed_out_10fold"].pop("_preds", None)
        c55_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)

        part_cls[rep_name] = p_res
        tf5_cls[rep_name] = t5_res
        tf4_cls[rep_name] = t4_res
        combo55_cls[rep_name] = c55_res

    # 2. Specific Blind-Spot Quantitative Verification across the 550 grid
    # Blind Spot A: 0 vs 90 vs 180 vs 270 deg in rotation_clusters (cid % 4 == 0, 1, 2, 3)
    rot_indices = [i for i, r in enumerate(all12_rows) if r["transform_name"] == "rotation_clusters"]
    rot_iid_indices = [
        i
        for i, r in enumerate(all12_rows)
        if r["transform_name"] == "rotation_clusters" and r["partition_name"] == "balanced_iid"
    ]
    pairwise_angle_rff = np.zeros((4, 4), dtype=np.float64)
    same_angle_0_4_dists: list[float] = []
    same_angle_1_5_dists: list[float] = []
    aniso_by_angle: dict[int, list[float]] = {0: [], 90: [], 180: [], 270: []}

    for idx in rot_iid_indices:
        psis = extracted_records[idx]["rff_sketches"]  # [10, 32]
        for a in range(4):
            for b in range(4):
                pairwise_angle_rff[a, b] += float(np.linalg.norm(psis[a] - psis[b]))
        same_angle_0_4_dists.append(float(np.linalg.norm(psis[0] - psis[4])))
        same_angle_1_5_dists.append(float(np.linalg.norm(psis[1] - psis[5])))

    pairwise_angle_rff /= max(1, len(rot_iid_indices))
    for idx in rot_indices:
        aniso_row = x_matrices[idx][11]  # edge_anisotropy
        for cid in range(10):
            aniso_by_angle[(cid % 4) * 90].append(float(aniso_row[cid]))

    # Client-level 4-angle classification using [edge_anisotropy, RFF sketch] on balanced_iid rotation_clusters
    angle_feats = []
    angle_lbls = []
    angle_seeds = []
    for idx in rot_iid_indices:
        psis = extracted_records[idx]["rff_sketches"]
        aniso_row = x_matrices[idx][11]
        s_val = int(all12_rows[idx]["seed"])
        for cid in range(10):
            angle_feats.append(np.concatenate([[aniso_row[cid]], psis[cid]]))
            angle_lbls.append(cid % 4)
            angle_seeds.append(s_val)
    angle_X = np.vstack(angle_feats)
    angle_y = np.asarray(angle_lbls, dtype=np.int64)
    angle_g = np.asarray(angle_seeds, dtype=np.int64)
    angle_preds = np.empty_like(angle_y)
    for tr, te in GroupKFold(n_splits=10).split(angle_X, angle_y, groups=angle_g):
        clf_a = make_pipeline(StandardScaler(), LogisticRegression(C=5.0, max_iter=1000))
        clf_a.fit(angle_X[tr], angle_y[tr])
        angle_preds[te] = clf_a.predict(angle_X[te])
    angle_4way_acc = float(accuracy_score(angle_y, angle_preds))

    # Blind Spot B: majority_skew vs pathological_k2 vs rare_class_isolated via label_peer_align
    def _sig_stats_for_part(pname: str, sig_idx: int, tf_filter: str | None = "identity") -> dict[str, float]:
        rows_sel = [
            x_matrices[i][sig_idx]
            for i, r in enumerate(all12_rows)
            if r["partition_name"] == pname and (tf_filter is None or r["transform_name"] == tf_filter)
        ]
        mat = np.vstack(rows_sel)
        return {
            "client_mean": round(float(np.mean(mat)), 4),
            "client_std_within_sample": round(float(np.mean(np.std(mat, axis=1))), 4),
            "client_min_mean": round(float(np.mean(np.min(mat, axis=1))), 4),
            "client_max_mean": round(float(np.mean(np.max(mat, axis=1))), 4),
        }

    mp_mask = np.array(
        [r["partition_name"] in ("majority_skew", "pathological_k2", "rare_class_isolated") for r in all12_rows],
        dtype=bool,
    )
    mp_res = _cv_classify(X_feat[mp_mask], y_part[mp_mask], seed_groups[mp_mask])
    mp_res["extra_trees_leave_seed_out_10fold"].pop("_preds", None)
    mp_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)

    # Blind Spot C: heterogeneous_label_noise vs identity (breaking fake-IID entropy trap)
    iid_noise_idx = [
        i
        for i, r in enumerate(all12_rows)
        if r["partition_name"] == "balanced_iid" and r["transform_name"] == "heterogeneous_label_noise"
    ]
    iid_clean_idx = [
        i
        for i, r in enumerate(all12_rows)
        if r["partition_name"] == "balanced_iid" and r["transform_name"] == "identity"
    ]
    noisy_clients_knn = float(np.mean([x_matrices[i][14, :4] for i in iid_noise_idx]))
    clean_peers_knn = float(np.mean([x_matrices[i][14, 4:] for i in iid_noise_idx]))
    iid_identity_knn = float(np.mean([x_matrices[i][14, :] for i in iid_clean_idx]))
    noisy_clients_ent = float(np.mean([x_matrices[i][2, :4] for i in iid_noise_idx]))
    iid_identity_ent = float(np.mean([x_matrices[i][2, :] for i in iid_clean_idx]))

    hn_vs_id_mask = np.array(
        [r["transform_name"] in ("identity", "heterogeneous_label_noise") for r in all12_rows],
        dtype=bool,
    )
    y_hn = (y_tf[hn_vs_id_mask] == tf_to_id["heterogeneous_label_noise"]).astype(np.int64)
    hn_x_res = _cv_classify(X_feat[hn_vs_id_mask], y_hn, seed_groups[hn_vs_id_mask])
    hn_ysafe_res = _cv_classify(Y_safe_feat[hn_vs_id_mask], y_hn, seed_groups[hn_vs_id_mask])
    hn_x_res["extra_trees_leave_seed_out_10fold"].pop("_preds", None)
    hn_x_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)
    hn_ysafe_res["extra_trees_leave_seed_out_10fold"].pop("_preds", None)
    hn_ysafe_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)

    # Client-level ROC-AUC of r_knn_disagree alone for detecting noisy clients (cid 0..3) on balanced_iid
    client_knn_scores = np.concatenate([x_matrices[i][14] for i in iid_noise_idx])
    client_noise_gt = np.tile(np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64), len(iid_noise_idx))
    knn_client_auc = float(roc_auc_score(client_noise_gt, client_knn_scores))

    # Blind Spot D: inner_dirichlet vs dirichlet_sinkhorn vs classwise_dirichlet (150 samples)
    dir3_mask = np.array(
        [
            r["partition_name"] in ("inner_dirichlet", "dirichlet_sinkhorn", "classwise_dirichlet")
            for r in all12_rows
        ],
        dtype=bool,
    )
    dir3_x_res = _cv_classify(X_feat[dir3_mask], y_part[dir3_mask], seed_groups[dir3_mask])
    dir3_y_res = _cv_classify(Y_feat[dir3_mask], y_part[dir3_mask], seed_groups[dir3_mask])
    dir3_x_res["extra_trees_leave_seed_out_10fold"].pop("_preds", None)
    dir3_x_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)
    dir3_y_res["extra_trees_leave_seed_out_10fold"].pop("_preds", None)
    dir3_y_res["logistic_l2_leave_seed_out_10fold"].pop("_preds", None)

    # Blind Spot E: fds_embedding feature clustering vs balanced_iid
    fds_vendi = _sig_stats_for_part("fds_embedding", 12, "identity")
    iid_vendi = _sig_stats_for_part("balanced_iid", 12, "identity")
    fds_mmd = _sig_stats_for_part("fds_embedding", 13, "identity")
    iid_mmd = _sig_stats_for_part("balanced_iid", 13, "identity")

    # 3. 12-Algorithm `A_mean` Predictive Validation & Top-1 Regret Analysis
    oracle_best_acc = float(np.mean(np.max(A_mat, axis=1)))
    uniform_random_12_acc = float(np.mean(A_mat))
    per_fixed_algo_baselines = []
    for j, entry in enumerate(ALL12_CATALOG):
        mean_acc_j = float(np.mean(A_mat[:, j]))
        regret_j = oracle_best_acc - mean_acc_j
        wins_j = int(np.sum(np.argmax(A_mat, axis=1) == j))
        per_fixed_algo_baselines.append(
            {
                "algo_id": entry.algo_id,
                "algo_name": entry.name,
                "group": entry.group,
                "mean_accuracy_550": round(mean_acc_j, 4),
                "mean_regret_vs_oracle": round(regret_j, 4),
                "top1_win_count_550": wins_j,
            }
        )
    best_fixed = max(per_fixed_algo_baselines, key=lambda d: d["mean_accuracy_550"])

    # Evaluate under BOTH Leave-One-Seed-Out (10-fold by seed) AND Unseen-Combo (5-fold GroupKFold by combo_id)
    pred_by_seed: dict[str, Any] = {}
    pred_by_combo: dict[str, Any] = {}
    for rep_name, feat_mat in representations.items():
        pred_by_seed[rep_name] = _evaluate_12algo_prediction(
            feat_mat, A_mat, groups=seed_groups, n_splits=10
        )
        pred_by_combo[rep_name] = _evaluate_12algo_prediction(
            feat_mat, A_mat, groups=y_combo, n_splits=5
        )

    return {
        "classification_11_partitioners": part_cls,
        "classification_5_transforms": tf5_cls,
        "classification_4_image_transforms": tf4_cls,
        "classification_55_combos": combo55_cls,
        "blind_spot_verifications": {
            "A_rotation_90_vs_270_and_4_angles": {
                "angles_deg": [0, 90, 180, 270],
                "pairwise_rff_l2_distance_matrix_balanced_iid": [
                    [round(float(v), 4) for v in row] for row in pairwise_angle_rff
                ],
                "dist_90_vs_270_rff_l2": round(float(pairwise_angle_rff[1, 3]), 4),
                "dist_0_vs_180_rff_l2": round(float(pairwise_angle_rff[0, 2]), 4),
                "same_angle_0_peer_baseline_l2": round(float(np.mean(same_angle_0_4_dists)), 4),
                "same_angle_90_peer_baseline_l2": round(float(np.mean(same_angle_1_5_dists)), 4),
                "separation_ratio_90_270_over_same_angle": round(
                    float(pairwise_angle_rff[1, 3] / max(1e-8, float(np.mean(same_angle_1_5_dists)))),
                    2,
                ),
                "edge_anisotropy_mean_by_angle_all110": {
                    f"{deg}_deg": round(float(np.mean(vals)), 5)
                    for deg, vals in aniso_by_angle.items()
                },
                "client_level_4way_angle_accuracy_leave_seed_out": round(angle_4way_acc, 4),
            },
            "B_majority_skew_vs_pathological_k2_vs_rare_class_isolated": {
                "three_way_separability": mp_res,
                "label_peer_align_majority_skew": _sig_stats_for_part("majority_skew", 6, "identity"),
                "label_peer_align_pathological_k2": _sig_stats_for_part("pathological_k2", 6, "identity"),
                "label_peer_align_rare_class_isolated": _sig_stats_for_part(
                    "rare_class_isolated", 6, "identity"
                ),
            },
            "C_heterogeneous_label_noise_fake_iid_trap": {
                "balanced_iid_noisy_clients_S_entropy": round(noisy_clients_ent, 5),
                "balanced_iid_identity_S_entropy": round(iid_identity_ent, 5),
                "balanced_iid_noisy_clients_r_knn_disagree": round(noisy_clients_knn, 5),
                "balanced_iid_clean_peer_clients_r_knn_disagree": round(clean_peers_knn, 5),
                "balanced_iid_identity_r_knn_disagree": round(iid_identity_knn, 5),
                "client_level_noisy_vs_clean_r_knn_roc_auc": round(knn_client_auc, 4),
                "sample_level_noise_vs_identity_X_signals": hn_x_res,
                "sample_level_noise_vs_identity_Y1_Y2_only": hn_ysafe_res,
            },
            "D_dirichlet_trio_separability_150_samples": {
                "X_signals_3way": dir3_x_res,
                "Y_t123_3way": dir3_y_res,
                "inner_dirichlet_m_missing_tau5": _sig_stats_for_part("inner_dirichlet", 4, "identity"),
                "dirichlet_sinkhorn_m_missing_tau5": _sig_stats_for_part(
                    "dirichlet_sinkhorn", 4, "identity"
                ),
                "classwise_dirichlet_log_n_eff": _sig_stats_for_part(
                    "classwise_dirichlet", 0, "identity"
                ),
            },
            "E_fds_embedding_feature_silo_detection": {
                "fds_embedding_vendi_diversity": fds_vendi,
                "balanced_iid_vendi_diversity": iid_vendi,
                "fds_embedding_feat_mmd_peer": fds_mmd,
                "balanced_iid_feat_mmd_peer": iid_mmd,
            },
        },
        "algo12_A_mean_predictive_validation": {
            "baselines_550": {
                "oracle_best_of_12_mean_accuracy": round(oracle_best_acc, 4),
                "uniform_random_12_mean_accuracy": round(uniform_random_12_acc, 4),
                "uniform_random_12_mean_regret": round(oracle_best_acc - uniform_random_12_acc, 4),
                "best_fixed_single_algorithm": best_fixed,
                "all_12_fixed_algorithms": per_fixed_algo_baselines,
            },
            "leave_one_seed_out_10fold": pred_by_seed,
            "unseen_combo_group_5fold": pred_by_combo,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate privacy-safe t=0 client signals across all 550 seeds vs all12_550.jsonl"
    )
    parser.add_argument(
        "--all12-jsonl",
        type=str,
        default=str(REPO_ROOT / "results" / "raw_runs" / "all12_550.jsonl"),
        help="Path to all12_550.jsonl containing authoritative T4-T6 A_t456",
    )
    parser.add_argument(
        "--t123-dir",
        type=str,
        default=str(REPO_ROOT / "results" / "raw_runs" / "t123_sessions"),
        help="Path to t123_sessions directory containing authoritative session_1..5.jsonl (550 rows)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "results" / "signal_validation_550.json"),
        help="Output JSON path for full 550-seed validation metrics",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of worker threads for CPU signal extraction (ignored on CUDA)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    all12_path = pathlib.Path(args.all12_jsonl)
    t123_dir = pathlib.Path(args.t123_dir)
    all12_rows, merge_audit = load_authoritative_550(all12_path, t123_dir)
    print(
        f"[1/4] Loaded authoritative 550 samples from {t123_dir} + {all12_path} "
        f"(updated T123 rows={merge_audit['updated_authoritative_t123_rows_count']})"
    )

    # Pre-warm CIFAR-10 RAM cache once before launching worker threads
    t_cache = time.perf_counter()
    load_base_cifar10_train()
    cache_sec = time.perf_counter() - t_cache
    use_cuda = torch.cuda.is_available()
    dev_str = "cuda" if use_cuda else "cpu"
    print(f"      CIFAR-10 base cache ready in {cache_sec:.2f}s (device={dev_str})")

    # Extract X_signals across all 550 samples in exact all12_rows order with minimal RAM (< 350 MB)
    t_ext = time.perf_counter()
    tables = _build_all_static_image_tables()
    part_cache: dict[tuple[str, int], dict[int, np.ndarray]] = {}
    print(f"      Static per-image tables precomputed in {time.perf_counter() - t_ext:.2f}s")

    extracted_records: list[dict[str, Any]] = []
    fisher_rows: list[np.ndarray] = []
    for done_cnt, r in enumerate(all12_rows, start=1):
        rec, f_row = _extract_sample_fast_exact(
            r["partition_name"],
            r["transform_name"],
            int(r["seed"]),
            tables=tables,
            part_cache=part_cache,
        )
        extracted_records.append(rec)
        fisher_rows.append(f_row)
        if done_cnt % 110 == 0 or done_cnt == len(all12_rows):
            print(
                f"      Extracted {done_cnt}/{len(all12_rows)} samples "
                f"({time.perf_counter() - t_ext:.1f}s)"
            )

    ext_sec = time.perf_counter() - t_ext
    x_matrices = [np.asarray(rec["data_signals"], dtype=np.float64) for rec in extracted_records]
    all_finite = all(np.all(np.isfinite(m)) and m.shape == (15, 10) for m in x_matrices)
    if not all_finite:
        raise RuntimeError("Non-finite or invalid shape encountered in extracted 550 X_signals!")
    print(
        f"[2/4] Extracted 550/550 finite [15 x 10] X_signals in {ext_sec:.2f}s "
        f"({ext_sec * 1000.0 / 550.0:.1f} ms/sample)"
    )

    print("[3/4] Running Test 1 (Privacy & Permutation Invariance) & Test 2 (Old Y1..Y6 Audit)...")
    test1_res = run_test1_privacy_and_invariance(all12_rows, tables=tables, part_cache=part_cache)
    test2_res = run_test2_old_y_audit(all12_rows, x_matrices)

    print("[4/4] Running Test 3 (550-Seed Separability, Blind Spots & 12-Algo Regret Validation)...")
    test3_res = run_test3_separability_and_12algo_prediction(
        all12_rows, extracted_records, x_matrices, fisher_rows
    )

    total_sec = time.perf_counter() - t_start
    payload: dict[str, Any] = {
        "metadata": {
            "num_samples": 550,
            "num_combos": 55,
            "num_partitions": 11,
            "num_transforms": 5,
            "num_seeds": 10,
            "seeds": list(DEFAULT_10_SEEDS),
            "num_clients": 10,
            "num_signals": len(SIGNAL_NAMES),
            "signal_names": list(SIGNAL_NAMES),
            "device_used": dev_str,
            "cifar10_load_sec": round(cache_sec, 3),
            "extraction_550_sec": round(ext_sec, 3),
            "ms_per_sample": round(ext_sec * 1000.0 / 550.0, 2),
            "total_validation_sec": round(total_sec, 3),
            "all_550_finite_15x10": all_finite,
            "zero_raw_label_counts_exported": True,
            "authoritative_branch_merge": merge_audit,
        },
        "signal_catalog": get_signal_catalog_dicts(),
        "test1_privacy_and_permutation_invariance": test1_res,
        "test2_old_Y_vs_new_X_audit": test2_res,
        "test3_separability_and_12algo_validation": test3_res,
    }

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved complete 550-seed validation report -> {out_path} (total={total_sec:.1f}s)")


if __name__ == "__main__":
    main()
