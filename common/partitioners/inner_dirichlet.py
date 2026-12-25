"""Inner Dirichlet partitioner (equal client sizes + per-client Dirichlet label skew)."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class InnerDirichletPartitioner(BasePartitioner):
    """Equal-quantity clients with per-client Dirichlet label skew."""

    def __init__(self, alpha: float = 0.3, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        classes = np.unique(y)
        C = len(classes)
        n = len(y)
        base, rem = divmod(n, K)
        target_sizes = [base + (1 if k < rem else 0) for k in range(K)]

        pools = {int(c): list(self._rng.permutation(np.where(y == c)[0])) for c in classes}
        q_mat = self._rng.dirichlet(np.full(C, self.alpha, dtype=np.float64), size=K)
        out: dict[int, list[int]] = {k: [] for k in range(K)}

        for k in self._rng.permutation(K):
            need = target_sizes[int(k)]
            probs = q_mat[int(k)].copy()
            while need > 0:
                avail = np.array([len(pools[int(c)]) > 0 for c in classes], dtype=bool)
                if not np.any(avail):
                    break
                mp = probs * avail
                mp = avail.astype(np.float64) if mp.sum() <= 0 else mp
                mp /= mp.sum()
                desired = self._rng.multinomial(need, mp)
                taken = 0
                for ic, c in enumerate(classes):
                    t = min(int(desired[ic]), len(pools[int(c)]))
                    if t > 0:
                        out[int(k)].extend(int(i) for i in pools[int(c)][:t])
                        del pools[int(c)][:t]
                        taken += t
                need -= taken
        return out
