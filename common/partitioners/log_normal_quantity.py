"""Log-normal quantity skew partitioner."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class LogNormalQuantityPartitioner(BasePartitioner):
    """Log-normal quantity skew across clients with IID label mix."""

    def __init__(self, sigma: float = 0.85, min_size: int = 50, **kwargs) -> None:
        super().__init__(**kwargs)
        self.sigma = float(sigma)
        self.min_size = int(min_size)

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        n = len(y)
        min_samples = min(self.min_size, max(1, n // (2 * K)))
        raw = self._rng.lognormal(0.0, self.sigma, size=K)
        probs = raw / raw.sum()

        rem_n = n - K * min_samples
        extra = np.floor(probs * rem_n).astype(np.int64)
        shortfall = int(rem_n - extra.sum())
        if shortfall > 0:
            extra[np.argsort(probs * rem_n - extra)[::-1][:shortfall]] += 1
        sizes = extra + min_samples

        idx = self._rng.permutation(n).astype(np.int64)
        out: dict[int, list[int]] = {}
        cur = 0
        for k, sz in enumerate(sizes):
            out[k] = idx[cur : cur + int(sz)].tolist()
            cur += int(sz)
        return out
