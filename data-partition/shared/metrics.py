"""Standard quantitative heterogeneity metrics for Federated Learning partitioning.

Formulas follow the survey (Khảo Sát Data Partitioning FL.pdf & FedArtML):
- Hellinger Distance: HD(p, q) = (1 / sqrt(2)) * ||sqrt(p) - sqrt(q)||_2 in [0, 1]
- Jensen-Shannon Divergence: JSD(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m) in [0, 1] (base 2)
- Earth Mover's / L1 Label Distance (Hsu et al., 2019): EMD(p, q) = sum_c |p_c - q_c| in [0, 2]
- Normalized Shannon Entropy: H_norm(p) = -sum_c p_c log(p_c) / log(C) in [0, 1]
- Quantity Coefficient of Variation: CV(|D_k|) = std(|D_k|) / mean(|D_k|)
- Quantity Gini Coefficient: N_gini in [0, 1)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def _normalize_dist(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return np.zeros_like(counts, dtype=np.float64)
    return counts / total


def client_label_distributions(
    partitions: Dict[int, np.ndarray],
    y: np.ndarray,
    num_classes: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-client label probability matrix, global prior, and client sizes.

    Returns:
        client_probs: shape (K, C)
        global_prior: shape (C,)
        sizes: shape (K,)
    """
    y = np.asarray(y, dtype=np.int64)
    if num_classes is None:
        num_classes = int(y.max()) + 1 if len(y) > 0 else 1

    global_counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    global_prior = _normalize_dist(global_counts)

    cids = sorted(partitions.keys())
    client_probs = np.zeros((len(cids), num_classes), dtype=np.float64)
    sizes = np.zeros(len(cids), dtype=np.int64)

    for row_idx, cid in enumerate(cids):
        idx = np.asarray(partitions[cid], dtype=np.int64)
        sizes[row_idx] = len(idx)
        if len(idx) > 0:
            counts = np.bincount(y[idx], minlength=num_classes).astype(np.float64)
            client_probs[row_idx] = _normalize_dist(counts)

    return client_probs, global_prior, sizes


def hellinger_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Hellinger distance HD(p, q) in [0, 1]."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence JSD(p, q) in [0, 1] (log base 2)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def emd_l1_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Categorical label Earth Mover's / L1 distance in [0, 2] (Hsu et al., 2019)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(np.sum(np.abs(p - q)))


def shannon_entropy(p: np.ndarray, normalized: bool = True) -> float:
    """Shannon entropy (normalized to [0, 1] if normalized=True, else in nats)."""
    p = np.asarray(p, dtype=np.float64)
    mask = p > 0
    if not np.any(mask):
        return 0.0
    h = float(-np.sum(p[mask] * np.log(p[mask])))
    if normalized:
        c = len(p)
        return h / float(np.log(c)) if c > 1 else 0.0
    return h


def effective_num_classes(p: np.ndarray) -> float:
    """Effective number of classes exp(H_nats(p))."""
    return float(np.exp(shannon_entropy(p, normalized=False)))


def mean_hellinger_distance(
    partitions: Dict[int, np.ndarray],
    y: np.ndarray,
    num_classes: Optional[int] = None,
) -> float:
    """Sample-weighted mean Hellinger distance across clients vs. global prior."""
    client_probs, global_prior, sizes = client_label_distributions(partitions, y, num_classes)
    total = sizes.sum()
    if total == 0:
        return 0.0
    weights = sizes / total
    hds = np.array([hellinger_distance(p, global_prior) for p in client_probs])
    return float(np.sum(weights * hds))


def mean_jsd(
    partitions: Dict[int, np.ndarray],
    y: np.ndarray,
    num_classes: Optional[int] = None,
) -> float:
    """Sample-weighted mean Jensen-Shannon divergence across clients vs. global prior."""
    client_probs, global_prior, sizes = client_label_distributions(partitions, y, num_classes)
    total = sizes.sum()
    if total == 0:
        return 0.0
    weights = sizes / total
    jsds = np.array([jensen_shannon_divergence(p, global_prior) for p in client_probs])
    return float(np.sum(weights * jsds))


def mean_emd_l1(
    partitions: Dict[int, np.ndarray],
    y: np.ndarray,
    num_classes: Optional[int] = None,
) -> float:
    """Sample-weighted mean L1 / EMD label distance across clients vs. global prior."""
    client_probs, global_prior, sizes = client_label_distributions(partitions, y, num_classes)
    total = sizes.sum()
    if total == 0:
        return 0.0
    weights = sizes / total
    emds = np.array([emd_l1_distance(p, global_prior) for p in client_probs])
    return float(np.sum(weights * emds))


def mean_normalized_entropy(
    partitions: Dict[int, np.ndarray],
    y: np.ndarray,
    num_classes: Optional[int] = None,
) -> float:
    """Unweighted mean normalized Shannon entropy across non-empty clients."""
    client_probs, _, sizes = client_label_distributions(partitions, y, num_classes)
    non_empty = sizes > 0
    if not np.any(non_empty):
        return 0.0
    entropies = [shannon_entropy(p, normalized=True) for p in client_probs[non_empty]]
    return float(np.mean(entropies))


def quantity_cv(partitions: Dict[int, np.ndarray]) -> float:
    """Coefficient of variation CV(|D_k|) = std(|D_k|) / mean(|D_k|)."""
    sizes = np.array([len(v) for v in partitions.values()], dtype=np.float64)
    mean = float(np.mean(sizes)) if len(sizes) > 0 else 0.0
    if mean <= 0:
        return 0.0
    return float(np.std(sizes) / mean)


def quantity_gini(partitions: Dict[int, np.ndarray]) -> float:
    """Gini coefficient of client dataset sizes in [0, 1)."""
    sizes = np.sort(np.array([len(v) for v in partitions.values()], dtype=np.float64))
    n = len(sizes)
    total = float(np.sum(sizes))
    if n == 0 or total <= 0:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * index - n - 1.0) * sizes) / (n * total))


def evaluate_partition(
    partitions: Dict[int, np.ndarray],
    y: Optional[np.ndarray] = None,
    num_classes: Optional[int] = None,
) -> Dict[str, float]:
    """Compute a unified summary dictionary of Non-IID metrics."""
    sizes = np.array([len(v) for v in partitions.values()], dtype=np.int64)
    summary: Dict[str, float] = {
        "num_clients": float(len(partitions)),
        "total_samples": float(np.sum(sizes)),
        "min_size": float(np.min(sizes)) if len(sizes) > 0 else 0.0,
        "max_size": float(np.max(sizes)) if len(sizes) > 0 else 0.0,
        "cv_size": quantity_cv(partitions),
        "gini_size": quantity_gini(partitions),
    }
    if y is not None:
        client_probs, _, c_sizes = client_label_distributions(partitions, y, num_classes)
        non_empty = c_sizes > 0
        eff_classes = (
            [effective_num_classes(p) for p in client_probs[non_empty]]
            if np.any(non_empty)
            else [0.0]
        )
        summary.update(
            {
                "hd": mean_hellinger_distance(partitions, y, num_classes),
                "jsd": mean_jsd(partitions, y, num_classes),
                "emd_l1": mean_emd_l1(partitions, y, num_classes),
                "entropy_norm": mean_normalized_entropy(partitions, y, num_classes),
                "mean_eff_classes": float(np.mean(eff_classes)),
            }
        )
    return summary
