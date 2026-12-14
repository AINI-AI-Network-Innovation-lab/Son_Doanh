"""Group 01 (IID Baseline): Balanced IID Partitioner.

Formula:
    P_i(x, y) ~= P_j(x, y) and |D_i| ~= |D_j| = N / K.

Explicitly permutes all sample indices before slicing to prevent the common
unshuffled-dataset bug (noted in flwr-datasets IidPartitioner).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.base import BasePartitioner, PartitionResult


class BalancedIIDPartitioner(BasePartitioner):
    """Uniform random shuffle followed by equal-sized slicing across K clients."""

    name = "balanced_iid"

    def __init__(self, num_clients: int, shuffle: bool = True, seed: int = 42) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        self.shuffle = bool(shuffle)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if y is None and X is None:
            raise ValueError("Provide at least X or y to determine dataset length.")
        n_samples = len(y) if y is not None else len(X)
        if n_samples < self.num_clients:
            raise ValueError(f"n_samples ({n_samples}) < num_clients ({self.num_clients})")

        indices = np.arange(n_samples, dtype=np.int64)
        if self.shuffle:
            indices = self._rng().permutation(indices)

        splits = np.array_split(indices, self.num_clients)
        partitions = {cid: split.astype(np.int64) for cid, split in enumerate(splits)}
        return PartitionResult(
            partitions=partitions,
            metadata={"strategy": self.name, "shuffled": self.shuffle},
        )
