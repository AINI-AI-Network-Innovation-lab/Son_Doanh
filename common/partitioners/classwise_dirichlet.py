"""Classwise Dirichlet partitioner with minimum client size retry."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class ClasswiseDirichletPartitioner(BasePartitioner):
    """Classic per-class Dirichlet split with retry for minimum client size."""

    def __init__(self, alpha: float = 0.25, min_size: int = 20, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        self.min_size = int(min_size)

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        classes = np.unique(y)
        alpha_vec = np.full(K, self.alpha, dtype=np.float64)

        best: dict[int, list[int]] = {k: [] for k in range(K)}
        best_min = -1
        for _ in range(25):
            buckets: dict[int, list[int]] = {k: [] for k in range(K)}
            for c in classes:
                idx_c = self._rng.permutation(np.where(y == c)[0])
                counts = self._rng.multinomial(len(idx_c), self._rng.dirichlet(alpha_vec))
                cur = 0
                for k, cnt in enumerate(counts):
                    if cnt > 0:
                        buckets[k].extend(idx_c[cur : cur + int(cnt)].tolist())
                        cur += int(cnt)
            cur_min = min(len(v) for v in buckets.values())
            if cur_min > best_min:
                best_min = cur_min
                best = buckets
            if cur_min >= self.min_size:
                return buckets
        return best
