"""Leak-free Low-Rank Linear NCA (`L-NCA`, r=16) + Manhattan (L1) / Euclidean (L2) Top-K retriever & Drift Gate.

Architecture (strictly matching `docs/experimental_methodology_and_results.md` Section 6):
  - Tier 1 (`L-NCA`):
      1. Clamped Z-score standardization fitted ONLY on reference samples:
         `z_j = (v_j - mu_j) / max(sigma_j, 0.01)` (query clipped to `[-5, 5]` to guard against outlier spikes).
      2. Softened Ridge initialization (`w_tilde_j = sqrt(w_j)` from multi-output Ridge onto `accuracy_mean`),
         taking the top `r = 16` SVD directions to initialize `Linear(60, 16, bias=False)`.
      3. AdamW optimization (`lr=1e-2`, `weight_decay=1e-2`) of `BatchNorm1d(Linear(z))` using
         unsquared Euclidean Soft-NN loss (`target_mode='combo'` for 55-combo Soft-NN NLL, or
         `target_mode='accuracy'` for continuous 12-D `accuracy_mean` Soft-NN MSE).
  - Tier 2 (Exact Flat Search in `float64`):
      Exact direct difference accumulation (`L1` Manhattan by default, or `L2` Euclidean) + `np.argpartition`
      in `< 0.1 ms` per query.
  - Calibrated Drift Gate (`tau_drift`):
      Empirical `p99` intra-combo pairwise distance in the fitted 16-D `L-NCA` space on reference samples,
      providing a data-driven threshold for OOD detection and phased dynamic FL drift triggering.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _extract_sample_signals_mat(sample: dict[str, Any]) -> list[list[float]]:
    if "data_signals" in sample:
        return sample["data_signals"]
    return sample["X_signals"]


def _extract_sample_summary_dict(
    sample: dict[str, Any],
    signal_names: list[str],
) -> dict[str, dict[str, float]]:
    existing = sample.get("data_signals_summary")
    if isinstance(existing, dict):
        return existing
    legacy = sample.get("X_summary")
    if isinstance(legacy, dict):
        return legacy
    mat = _extract_sample_signals_mat(sample)
    out: dict[str, dict[str, float]] = {}
    for name, row in zip(signal_names, mat):
        arr = np.asarray(row, dtype=np.float64)
        out[str(name)] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=0)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }
    return out


def _extract_sample_accuracy_mean(sample: dict[str, Any]) -> list[float]:
    if "accuracy_mean" in sample:
        return [float(x) for x in sample["accuracy_mean"]]
    return [float(x) for x in sample["A_mean"]]


def summary_dict_to_vec60(
    summary: dict[str, dict[str, float]],
    signal_names: list[str],
) -> np.ndarray:
    """Convert `{signal: {mean, std, min, max}}` into canonical 60-D float64 vector."""
    vals: list[float] = []
    for s_name in signal_names:
        st = summary[s_name]
        vals.extend(
            [
                float(st["mean"]),
                float(st["std"]),
                float(st["min"]),
                float(st["max"]),
            ]
        )
    return np.asarray(vals, dtype=np.float64)


@dataclass
class LNCARetriever:
    """Fitted leak-free Tier-1 `L-NCA` projection (`60 -> r`) + Tier-2 exact `L1`/`L2` Top-K index."""

    signal_names: list[str]
    rank: int
    target_mode: str
    z_floor: float
    z_clip: float
    mu: np.ndarray               # [1, D]
    sd: np.ndarray               # [1, D]
    proj_weight: np.ndarray      # [r, D] float64
    bn_mean: np.ndarray          # [1, r] float64
    bn_var: np.ndarray           # [1, r] float64
    bn_gamma: np.ndarray         # [1, r] float64
    bn_beta: np.ndarray          # [1, r] float64
    bn_eps: float
    ref_samples: list[dict[str, Any]]
    ref_embeddings: np.ndarray   # [N_ref, r] float64
    intra_p95_l1: float
    intra_p99_l1: float
    inter_p05_l1: float
    intra_p95_l2: float
    intra_p99_l2: float
    inter_p05_l2: float

    @classmethod
    def fit(
        cls,
        reference_samples: list[dict[str, Any]],
        signal_names: list[str],
        *,
        rank: int = 16,
        target_mode: str = "combo",
        epochs: int = 120,
        lr: float = 1e-2,
        weight_decay: float = 1e-2,
        z_floor: float = 0.01,
        z_clip: float = 5.0,
        ridge_lambda: float = 10.0,
        seed: int = 42,
    ) -> "LNCARetriever":
        """Fit `L-NCA` strictly on `reference_samples` (never touching any held-out query sample)."""
        if not reference_samples:
            raise ValueError("reference_samples must be non-empty")

        sig_list = [str(s) for s in signal_names]
        V = np.vstack(
            [
                summary_dict_to_vec60(_extract_sample_summary_dict(s, sig_list), sig_list)
                for s in reference_samples
            ]
        ).astype(np.float64)
        A = np.vstack([_extract_sample_accuracy_mean(s) for s in reference_samples]).astype(np.float64)

        n_ref, d_in = V.shape
        eff_rank = max(2, min(int(rank), d_in, max(2, n_ref - 1)))

        mu = V.mean(axis=0, keepdims=True)
        sd = np.maximum(V.std(axis=0, ddof=0, keepdims=True), float(z_floor))
        Z_tr = (V - mu) / sd

        # Softened Ridge sensitivity initialization (Option 1a -> SVD top-r)
        Ac = A - A.mean(axis=0, keepdims=True)
        B = np.linalg.solve(Z_tr.T @ Z_tr + float(ridge_lambda) * np.eye(d_in), Z_tr.T @ Ac)
        w_raw = np.linalg.norm(B, axis=1)
        w_raw_mean = float(np.mean(w_raw))
        w_sqrt = np.sqrt(w_raw / w_raw_mean) if w_raw_mean > 1e-12 else np.ones(d_in, dtype=np.float64)
        w_sqrt = w_sqrt / max(float(np.mean(w_sqrt)), 1e-12)

        _, _, vt = np.linalg.svd(Z_tr * w_sqrt[None, :], full_matrices=False)
        w_init = (vt[:eff_rank] * w_sqrt[None, :]).astype(np.float32)

        # Determine effective supervision mode
        has_combo = all(s.get("combo_id") is not None for s in reference_samples)
        mode = str(target_mode).strip().lower()
        if mode == "combo" and not has_combo:
            mode = "accuracy"

        prev_rng = torch.get_rng_state()
        torch.manual_seed(int(seed))
        try:
            Xtr_t = torch.tensor(Z_tr, dtype=torch.float32)
            lin = nn.Linear(d_in, eff_rank, bias=False)
            with torch.no_grad():
                lin.weight.copy_(torch.tensor(w_init, dtype=torch.float32))
            bn = nn.BatchNorm1d(eff_rank)
            opt = torch.optim.AdamW(
                list(lin.parameters()) + list(bn.parameters()),
                lr=float(lr),
                weight_decay=float(weight_decay),
            )
            eye_mask = torch.eye(n_ref, dtype=torch.bool)

            if mode == "combo":
                y_combos = np.array([int(s["combo_id"]) for s in reference_samples], dtype=np.int64)
                ytr_t = torch.tensor(y_combos, dtype=torch.long)
                same_y = (ytr_t[:, None] == ytr_t[None, :]) & (~eye_mask)
                valid_rows = same_y.any(dim=1)
                if bool(valid_rows.any()):
                    for _ in range(int(epochs)):
                        opt.zero_grad()
                        E = bn(lin(Xtr_t))
                        dist = torch.cdist(E, E, p=2.0)
                        alpha = F.softmax(-dist.masked_fill(eye_mask, 1e9), dim=1)
                        p_pos = (alpha * same_y.float()).sum(dim=1)[valid_rows].clamp_min(1e-8)
                        loss = -torch.log(p_pos).mean()
                        loss.backward()
                        opt.step()
            elif mode == "accuracy":
                Ytr_t = torch.tensor(A, dtype=torch.float32)
                for _ in range(int(epochs)):
                    opt.zero_grad()
                    E = bn(lin(Xtr_t))
                    dist = torch.cdist(E, E, p=2.0)
                    alpha = F.softmax(-dist.masked_fill(eye_mask, 1e9), dim=1)
                    pred_A = alpha @ Ytr_t
                    loss = F.mse_loss(pred_A, Ytr_t)
                    loss.backward()
                    opt.step()
            else:
                raise ValueError(f"Unsupported L-NCA target_mode='{target_mode}', expected 'combo' or 'accuracy'")

            bn.eval()
            proj_weight = lin.weight.detach().cpu().numpy().astype(np.float64)
            bn_mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)[None, :]
            bn_var = bn.running_var.detach().cpu().numpy().astype(np.float64)[None, :]
            bn_gamma = bn.weight.detach().cpu().numpy().astype(np.float64)[None, :]
            bn_beta = bn.bias.detach().cpu().numpy().astype(np.float64)[None, :]
            bn_eps = float(bn.eps)
        finally:
            torch.set_rng_state(prev_rng)

        # Compute exact float64 reference embeddings
        ref_raw = Z_tr @ proj_weight.T
        ref_emb = ((ref_raw - bn_mean) / np.sqrt(bn_var + bn_eps)) * bn_gamma + bn_beta

        # Calibrate intra-combo vs inter-combo distance thresholds for Drift Gate & OOD indicator
        intra_l1, inter_l1 = _calibrate_regime_distances(ref_emb, reference_samples, metric="l1")
        intra_l2, inter_l2 = _calibrate_regime_distances(ref_emb, reference_samples, metric="l2")

        return cls(
            signal_names=sig_list,
            rank=eff_rank,
            target_mode=mode,
            z_floor=float(z_floor),
            z_clip=float(z_clip),
            mu=mu,
            sd=sd,
            proj_weight=proj_weight,
            bn_mean=bn_mean,
            bn_var=bn_var,
            bn_gamma=bn_gamma,
            bn_beta=bn_beta,
            bn_eps=bn_eps,
            ref_samples=list(reference_samples),
            ref_embeddings=ref_emb,
            intra_p95_l1=intra_l1[0],
            intra_p99_l1=intra_l1[1],
            inter_p05_l1=inter_l1,
            intra_p95_l2=intra_l2[0],
            intra_p99_l2=intra_l2[1],
            inter_p05_l2=inter_l2,
        )

    def embed_summary(
        self,
        query_summary: dict[str, dict[str, float]],
        *,
        clip_query: bool = True,
    ) -> np.ndarray:
        """Project a single query summary dict into the 16-D `L-NCA` space (float64 `[r]`)."""
        q_vec = summary_dict_to_vec60(query_summary, self.signal_names)[None, :]
        z_q = (q_vec - self.mu) / self.sd
        if clip_query and self.z_clip > 0:
            z_q = np.clip(z_q, -self.z_clip, self.z_clip)
        e_raw = z_q @ self.proj_weight.T
        e_bn = ((e_raw - self.bn_mean) / np.sqrt(self.bn_var + self.bn_eps)) * self.bn_gamma + self.bn_beta
        return e_bn[0]

    def drift_threshold(self, metric: str = "l1") -> float:
        """Return calibrated `p99` intra-regime threshold for Drift Gate / OOD detection."""
        m = str(metric).strip().lower()
        return self.intra_p99_l1 if m == "l1" else self.intra_p99_l2

    @staticmethod
    def embedding_distance(e_a: np.ndarray, e_b: np.ndarray, metric: str = "l1") -> float:
        """Exact `float64` distance (`l1` Manhattan or `l2` Euclidean) between two `L-NCA` embeddings."""
        diff = np.abs(np.asarray(e_a, dtype=np.float64) - np.asarray(e_b, dtype=np.float64))
        m = str(metric).strip().lower()
        if m == "l1":
            return float(np.sum(diff))
        if m == "l2":
            return float(np.sqrt(np.sum(diff * diff)))
        raise ValueError(f"Unsupported metric='{metric}', expected 'l1' or 'l2'")

    def retrieve_top_k(
        self,
        query_summary: dict[str, dict[str, float]],
        *,
        top_k: int = 60,
        metric: str = "l1",
        clip_query: bool = True,
    ) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
        """Exact Tier-2 flat scan (`float64` + `np.argpartition`) in `L-NCA` space."""
        e_q = self.embed_summary(query_summary, clip_query=clip_query)
        diff = np.abs(self.ref_embeddings - e_q[None, :])
        m = str(metric).strip().lower()
        if m == "l1":
            dists = np.sum(diff, axis=1)
        elif m == "l2":
            dists = np.sqrt(np.sum(diff * diff, axis=1))
        else:
            raise ValueError(f"Unsupported metric='{metric}', expected 'l1' or 'l2'")

        k_eff = max(1, min(int(top_k), len(self.ref_samples)))
        if k_eff < len(dists):
            part_idx = np.argpartition(dists, k_eff - 1)[:k_eff]
            order = part_idx[np.argsort(dists[part_idx], kind="mergesort")]
        else:
            order = np.argsort(dists, kind="mergesort")

        top_samples = [self.ref_samples[int(i)] for i in order]
        top_dists = [round(float(dists[int(i)]), 4) for i in order]
        tau = self.drift_threshold(m)
        top10_med = float(np.median(top_dists[: min(10, len(top_dists))]))
        nearest_d = float(top_dists[0])
        ood_status = "in_distribution" if top10_med <= tau * 1.15 else "out_of_distribution"

        meta = {
            "method": f"L-NCA(r={self.rank}, target={self.target_mode}) + {'Manhattan(L1)' if m == 'l1' else 'Euclidean(L2)'}",
            "metric": m,
            "embedding_dim": self.rank,
            "top_k": k_eff,
            "nearest_dist": round(nearest_d, 4),
            "median_top10_dist": round(top10_med, 4),
            "intra_regime_p99_threshold": round(float(tau), 4),
            "ood_status": ood_status,
        }
        return top_samples, top_dists, meta


def _calibrate_regime_distances(
    ref_emb: np.ndarray,
    ref_samples: list[dict[str, Any]],
    *,
    metric: str = "l1",
) -> tuple[tuple[float, float], float]:
    """Compute `(intra_p95, intra_p99)` and `inter_p05` pairwise distances across reference combos."""
    n = len(ref_samples)
    if n < 2:
        return (1.0, 1.5), 2.0

    diff = np.abs(ref_emb[:, None, :] - ref_emb[None, :, :])
    D = np.sum(diff, axis=2) if metric == "l1" else np.sqrt(np.sum(diff * diff, axis=2))
    tri_i, tri_j = np.triu_indices(n, k=1)

    has_combo = all(s.get("combo_id") is not None for s in ref_samples)
    if not has_combo:
        all_d = D[tri_i, tri_j]
        return (float(np.percentile(all_d, 10)), float(np.percentile(all_d, 20))), float(np.percentile(all_d, 50))

    combos = np.array([int(s["combo_id"]) for s in ref_samples], dtype=np.int64)
    same = combos[tri_i] == combos[tri_j]
    intra_vals = D[tri_i[same], tri_j[same]]
    inter_vals = D[tri_i[~same], tri_j[~same]]

    if len(intra_vals) == 0:
        all_d = D[tri_i, tri_j]
        return (float(np.percentile(all_d, 10)), float(np.percentile(all_d, 20))), float(np.percentile(all_d, 50))

    p95 = float(np.percentile(intra_vals, 95))
    p99 = float(np.percentile(intra_vals, 99))
    inter_p05 = float(np.percentile(inter_vals, 5)) if len(inter_vals) > 0 else p99 * 1.5
    return (p95, p99), inter_p05


_LNCA_CACHE: dict[tuple[str, int, str, int], LNCARetriever] = {}


def get_or_fit_lnca_retriever(
    reference_samples: list[dict[str, Any]],
    signal_names: list[str],
    *,
    rank: int = 16,
    target_mode: str = "combo",
    seed: int = 42,
) -> LNCARetriever:
    """Return cached leak-free `LNCARetriever` keyed by exact reference sample_key set."""
    keys_joined = "|".join(str(s.get("sample_key", idx)) for idx, s in enumerate(reference_samples))
    pool_hash = hashlib.sha256(keys_joined.encode("utf-8")).hexdigest()[:16]
    cache_key = (pool_hash, int(rank), str(target_mode).strip().lower(), int(seed))
    cached = _LNCA_CACHE.get(cache_key)
    if cached is not None:
        return cached
    retriever = LNCARetriever.fit(
        reference_samples=reference_samples,
        signal_names=signal_names,
        rank=rank,
        target_mode=target_mode,
        seed=seed,
    )
    _LNCA_CACHE[cache_key] = retriever
    return retriever
