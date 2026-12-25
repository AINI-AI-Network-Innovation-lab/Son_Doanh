"""Balanced IID random partitioner."""

from __future__ import annotations

import numpy as np

from common.BasePartitioner import BasePartitioner


class IidPartitioner(BasePartitioner):
    """Balanced IID random split across all clients."""

    def _build_partitions(self) -> dict[int, list[int]]:
        num_samples = len(self.dataset)
        if self.num_partitions is None or self.num_partitions <= 0 or self.num_partitions > num_samples:
            raise ValueError("so luong partition khong hop le")
        shuffled_indices = self._rng.permutation(num_samples)
        splits = np.array_split(shuffled_indices, self.num_partitions)
        return {pid: indices.tolist() for pid, indices in enumerate(splits)}
