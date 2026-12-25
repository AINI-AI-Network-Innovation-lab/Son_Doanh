"""Rare-class isolated partitioner (Scenario S4)."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class RareClassIsolatedPartitioner(BasePartitioner):
    """20% clients hold exclusive ownership of 2 rare classes."""

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        classes = self._rng.permutation(np.unique(y))
        rare_classes = [int(classes[0]), int(classes[1])]
        common_classes = [int(c) for c in classes[2:]]

        n_rare_clients = max(1, min(2, int(round(0.2 * K))))
        rare_clients = list(range(n_rare_clients))
        common_clients = list(range(n_rare_clients, K)) or [K - 1]

        out: dict[int, list[int]] = {k: [] for k in range(K)}
        for pos, rc in enumerate(rare_classes):
            idx_r = self._rng.permutation(np.where(y == rc)[0])
            idx_r = idx_r[: max(40, len(idx_r) // 4)]
            owner = rare_clients[pos % len(rare_clients)]
            out[owner].extend(idx_r.tolist())

        for cc in common_classes:
            idx_c = self._rng.permutation(np.where(y == cc)[0])
            for k, chunk in zip(common_clients, np.array_split(idx_c, len(common_clients))):
                out[k].extend(chunk.tolist())
        return out
