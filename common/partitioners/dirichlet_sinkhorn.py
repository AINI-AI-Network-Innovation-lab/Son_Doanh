"""Optimal-Transport Sinkhorn-Knopp IPF Dirichlet partitioner."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class DirichletSinkhornPartitioner(BasePartitioner):
    """Exact equal client sizes with Dirichlet label skew via Sinkhorn-Knopp IPF."""

    def __init__(self, alpha: float = 0.2, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        classes = np.unique(y)
        C = len(classes)
        n = len(y)

        pools = {int(c): self._rng.permutation(np.where(y == c)[0]) for c in classes}
        row_t = np.array([len(pools[int(c)]) for c in classes], dtype=np.int64)
        base, rem = divmod(n, K)
        col_t = np.array([base + (1 if k < rem else 0) for k in range(K)], dtype=np.int64)

        M = np.zeros((C, K), dtype=np.float64)
        for r in range(C):
            M[r] = self._rng.dirichlet(np.full(K, self.alpha)) * row_t[r]
        M = np.maximum(M, 1e-12)

        for _ in range(35):
            M *= (row_t / M.sum(axis=1))[:, None]
            M *= (col_t / M.sum(axis=0))[None, :]

        M_int = np.floor(M).astype(np.int64)
        r_def = row_t - M_int.sum(axis=1)
        c_def = col_t - M_int.sum(axis=0)
        for flat in np.argsort(M - M_int, axis=None)[::-1]:
            r, c = divmod(int(flat), K)
            if r_def[r] > 0 and c_def[c] > 0:
                M_int[r, c] += 1
                r_def[r] -= 1
                c_def[c] -= 1
        while r_def.sum() > 0:
            r = int(np.argmax(r_def))
            c = int(np.argmax(c_def))
            M_int[r, c] += 1
            r_def[r] -= 1
            c_def[c] -= 1

        out: dict[int, list[int]] = {k: [] for k in range(K)}
        for r, cls in enumerate(classes):
            pool = pools[int(cls)]
            cur = 0
            for k in range(K):
                cnt = int(M_int[r, k])
                if cnt > 0:
                    out[k].extend(pool[cur : cur + cnt].tolist())
                    cur += cnt
        return out
