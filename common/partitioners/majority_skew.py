"""Majority skew partitioner (Scenario S3)."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class MajoritySkewPartitioner(BasePartitioner):
    """70% clients share the same 2 majority classes; 30% are balanced."""

    def _build_partitions(self) -> dict[int, list[int]]:
        y = self._get_labels()
        K = int(self.num_partitions)
        classes = self._rng.permutation(np.unique(y))
        maj_classes = {int(classes[0]), int(classes[1])}
        n_maj = max(1, int(round(0.7 * K)))
        maj_clients = list(range(n_maj))
        bal_clients = list(range(n_maj, K)) or [K - 1]

        out: dict[int, list[int]] = {k: [] for k in range(K)}
        for c in classes:
            idx_c = self._rng.permutation(np.where(y == c)[0])
            if int(c) in maj_classes:
                cut = int(0.8 * len(idx_c))
                for k, chunk in zip(maj_clients, np.array_split(idx_c[:cut], len(maj_clients))):
                    out[k].extend(chunk.tolist())
                for k, chunk in zip(bal_clients, np.array_split(idx_c[cut:], len(bal_clients))):
                    out[k].extend(chunk.tolist())
            else:
                for k, chunk in zip(bal_clients, np.array_split(idx_c, len(bal_clients))):
                    out[k].extend(chunk.tolist())
        return out
