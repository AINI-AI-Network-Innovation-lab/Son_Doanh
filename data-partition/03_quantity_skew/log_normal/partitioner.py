"""Group 03 (Quantity Skew): Log-Normal Quantity Split.

Formula:
    s_k ~ LogNormal(0, sigma^2),  |D_k| = floor(N * s_k / sum_j s_j) (adjusted to sum to N).

Recommended in FedLab (Zeng et al., 2023) & the survey because LogNormal is strictly
positive and produces a smooth right-skewed tail without starving clients to 0 samples.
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


class LogNormalQuantityPartitioner(BasePartitioner):
    """Quantity Skew partitioner using Log-Normal client sizes with IID labels."""

    name = "log_normal_quantity"

    def __init__(
        self,
        num_clients: int,
        sigma: float = 0.8,
        min_samples: int = 10,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        if sigma < 0:
            raise ValueError(f"sigma must be >= 0, got {sigma}")
        if min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {min_samples}")
        self.sigma = float(sigma)
        self.min_samples = int(min_samples)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if y is None and X is None:
            raise ValueError("Provide at least X or y.")
        n_samples = len(y) if y is not None else len(X)
        if n_samples < self.num_clients * self.min_samples:
            raise ValueError("Not enough samples to satisfy min_samples per client.")

        rng = self._rng()
        raw = rng.lognormal(mean=0.0, sigma=self.sigma, size=self.num_clients)
        probs = raw / raw.sum()

        # Guarantee min_samples floor, then allocate remaining samples proportionally
        remaining = n_samples - self.num_clients * self.min_samples
        extra_float = probs * remaining
        extra_int = np.floor(extra_float).astype(np.int64)
        shortfall = int(remaining - extra_int.sum())
        if shortfall > 0:
            top_idx = np.argsort(extra_float - extra_int)[::-1][:shortfall]
            extra_int[top_idx] += 1

        sizes = extra_int + self.min_samples
        indices = rng.permutation(n_samples).astype(np.int64)

        partitions = {}
        cursor = 0
        for cid, size in enumerate(sizes):
            partitions[cid] = indices[cursor : cursor + int(size)]
            cursor += int(size)

        return PartitionResult(
            partitions=partitions,
            metadata={"strategy": self.name, "sigma": self.sigma, "sizes": sizes.tolist()},
        )
