"""Group 04 (Feature Distribution Skew): Label-Free Embedding Clustering (FDS, NeurIPS 2026).

Mechanism (Siomos et al., NeurIPS 2026):
    1. Standardize feature embeddings z_i = phi(x_i) (label-free, works for Seg/Det/SSL).
    2. Cluster embeddings into G geometric/semantic clusters using K-Means.
    3. Distribute each cluster g across K clients via p_g ~ Dir_K(alpha * 1_K).

Produces strong P_i(x) != P_j(x) while keeping raw data clean and uncorrupted.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.base import BasePartitioner, PartitionResult


def _numpy_kmeans(
    Z: np.ndarray, n_clusters: int, rng: np.random.Generator, max_iter: int = 50
) -> np.ndarray:
    """Lightweight K-Means++ in pure NumPy (used when scikit-learn is unavailable)."""
    n = Z.shape[0]
    centers = np.empty((n_clusters, Z.shape[1]), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = Z[first]
    min_sq_dists = np.sum((Z - centers[0]) ** 2, axis=1)

    for c in range(1, n_clusters):
        total = float(min_sq_dists.sum())
        if total <= 0:
            idx = int(rng.integers(0, n))
        else:
            probs = min_sq_dists / total
            idx = int(rng.choice(n, p=probs))
        centers[c] = Z[idx]
        sq_dists = np.sum((Z - centers[c]) ** 2, axis=1)
        min_sq_dists = np.minimum(min_sq_dists, sq_dists)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        dists = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(n_clusters):
            mask = labels == c
            if np.any(mask):
                centers[c] = Z[mask].mean(axis=0)
    return labels


class FDSEmbeddingPartitioner(BasePartitioner):
    """Label-free Feature Distribution Skew via embedding clustering + Dirichlet assignment."""

    name = "fds_embedding_clustering"

    def __init__(
        self,
        num_clients: int,
        n_clusters: int = 5,
        alpha: float = 0.2,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        if n_clusters < 2:
            raise ValueError(f"n_clusters must be >= 2, got {n_clusters}")
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.n_clusters = int(n_clusters)
        self.alpha = float(alpha)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if X is None:
            raise ValueError("FDSEmbeddingPartitioner requires feature embeddings X.")
        Z = np.asarray(X, dtype=np.float64)
        mean = Z.mean(axis=0, keepdims=True)
        std = Z.std(axis=0, keepdims=True) + 1e-8
        Z_norm = (Z - mean) / std
        rng = self._rng()

        try:
            from sklearn.cluster import KMeans

            km = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.seed)
            cluster_ids = km.fit_predict(Z_norm).astype(np.int64)
        except ImportError:
            cluster_ids = _numpy_kmeans(Z_norm, self.n_clusters, rng=rng)

        partitions_list: dict[int, list[int]] = {k: [] for k in range(self.num_clients)}
        alpha_vec = np.full(self.num_clients, self.alpha, dtype=np.float64)

        for g in range(self.n_clusters):
            idx_g = rng.permutation(np.where(cluster_ids == g)[0])
            if len(idx_g) == 0:
                continue
            props = rng.dirichlet(alpha_vec)
            counts = rng.multinomial(len(idx_g), props)
            cursor = 0
            for cid, cnt in enumerate(counts):
                if cnt > 0:
                    partitions_list[cid].extend(idx_g[cursor : cursor + int(cnt)].tolist())
                    cursor += int(cnt)

        partitions = {
            cid: np.asarray(idxs, dtype=np.int64) for cid, idxs in partitions_list.items()
        }
        return PartitionResult(
            partitions=partitions,
            metadata={
                "strategy": self.name,
                "n_clusters": self.n_clusters,
                "alpha": self.alpha,
                "cluster_ids": cluster_ids,
            },
        )
