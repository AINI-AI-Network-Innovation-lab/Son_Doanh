"""Coupled quantity-label skew partitioner (Scenario S5)."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class CoupledQtyLabelPartitioner(BasePartitioner):
    """Power-law sizes where largest clients have the strongest label skew."""

    def __init__(self, min_size: int = 100, **kwargs) -> None:
        super().__init__(**kwargs)
        self.min_size = int(min_size)

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        n = len(y)
        classes = np.unique(y)
        C = len(classes)

        raw_sz = np.arange(1, K + 1, dtype=np.float64) ** -0.9
        probs_sz = raw_sz / raw_sz.sum()
        min_sz = min(self.min_size, max(1, n // (2 * K)))
        rem = n - K * min_sz
        extra = np.floor(probs_sz * rem).astype(np.int64)
        extra[0] += rem - int(extra.sum())
        target_sizes = extra + min_sz

        pools = {int(c): list(self._rng.permutation(np.where(y == c)[0])) for c in classes}
        out: dict[int, list[int]] = {k: [] for k in range(K)}

        alphas = np.geomspace(0.08, 2.0, K)
        for k in range(K):
            need = int(target_sizes[k])
            q = self._rng.dirichlet(np.full(C, float(alphas[k]), dtype=np.float64))
            while need > 0:
                avail = np.array([len(pools[int(c)]) > 0 for c in classes], dtype=bool)
                if not np.any(avail):
                    break
                mp = q * avail
                mp = avail.astype(np.float64) if mp.sum() <= 0 else mp
                mp /= mp.sum()
                desired = self._rng.multinomial(need, mp)
                taken = 0
                for ic, c in enumerate(classes):
                    t = min(int(desired[ic]), len(pools[int(c)]))
                    if t > 0:
                        out[k].extend(int(i) for i in pools[int(c)][:t])
                        del pools[int(c)][:t]
                        taken += t
                need -= taken
        return out
