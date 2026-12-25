"""Feature Distribution Skew (FDS) embedding clustering partitioner."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class FdsEmbeddingPartitioner(BasePartitioner):
    """Label-free k-means clustering on 6-D image descriptors + Dirichlet split."""

    def __init__(self, n_clusters: int = 6, alpha: float = 0.2, **kwargs) -> None:
        super().__init__(**kwargs)
        self.n_clusters = int(n_clusters)
        self.alpha = float(alpha)

    def _build_partitions(self) -> dict[int, list[int]]:
        feats = self._get_image_features()
        K = int(self.num_partitions)
        if feats is None or len(feats) < self.n_clusters:
            shuffled = self._rng.permutation(len(self.dataset))
            return {pid: s.tolist() for pid, s in enumerate(np.array_split(shuffled, K))}

        Z = (feats - feats.mean(axis=0, keepdims=True)) / (
            feats.std(axis=0, keepdims=True) + 1e-8
        )
        centers = Z[self._rng.choice(len(Z), size=self.n_clusters, replace=False)].copy()
        sub = Z[self._rng.choice(len(Z), size=min(8000, len(Z)), replace=False)]
        for _ in range(15):
            dists = ((sub[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            lbls = np.argmin(dists, axis=1)
            for g in range(self.n_clusters):
                mask = lbls == g
                if np.any(mask):
                    centers[g] = sub[mask].mean(axis=0)
        full_dists = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        cluster_ids = np.argmin(full_dists, axis=1)

        buckets: dict[int, list[int]] = {k: [] for k in range(K)}
        alpha_vec = np.full(K, self.alpha, dtype=np.float64)
        for g in range(self.n_clusters):
            idx_g = self._rng.permutation(np.where(cluster_ids == g)[0])
            if len(idx_g) == 0:
                continue
            counts = self._rng.multinomial(len(idx_g), self._rng.dirichlet(alpha_vec))
            cur = 0
            for k, cnt in enumerate(counts):
                if cnt > 0:
                    buckets[k].extend(idx_g[cur : cur + int(cnt)].tolist())
                    cur += int(cnt)
        return buckets
