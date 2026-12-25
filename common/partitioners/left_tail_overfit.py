"""Left-tail overfit partitioner (Scenario M5)."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner
from common.partitioners.inner_dirichlet import InnerDirichletPartitioner


class LeftTailOverfitPartitioner(BasePartitioner):
    """20% clients hold only ``max_tail_samples`` samples of a single dominant class."""

    def __init__(self, alpha: float = 0.5, max_tail_samples: int = 40, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        self.max_tail_samples = int(max_tail_samples)

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        n_small = max(1, int(round(0.2 * K)))
        small_clients = set(range(n_small))

        inner = InnerDirichletPartitioner(
            alpha=self.alpha, num_partitions=K, dataset=self.dataset, seed=self._seed
        )
        inner._labels_cache = y
        base_parts = inner._build_partitions()

        out: dict[int, list[int]] = {}
        for k, idx_list in base_parts.items():
            idx = np.asarray(idx_list, dtype=np.int64)
            if k in small_clients and len(idx) > 0:
                cls_counts = np.bincount(y[idx])
                dom = int(np.argmax(cls_counts))
                dom_idx = idx[y[idx] == dom]
                out[k] = dom_idx[: min(self.max_tail_samples, len(dom_idx))].tolist()
            else:
                out[k] = idx_list
        return out
