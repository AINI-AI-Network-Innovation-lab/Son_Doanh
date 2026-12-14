"""Group 02 (Label Distribution Skew): Client-wise / Inner Dirichlet Partitioner.

Formula:
    1. Lock target client sizes |D_k| (equal by default -> zero accidental Quantity Skew).
    2. For each client k, draw class proportions q_k ~ Dir_C(alpha * 1_C)
       (or prior-scaled Dir_C(alpha * p) if prior_scaled=True).
    3. Allocate samples without replacement, dynamically re-normalizing over remaining
       non-empty class pools so every client reaches its exact target size |D_k|
       without class-order bias.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.base import BasePartitioner, PartitionResult


class InnerDirichletPartitioner(BasePartitioner):
    """Client-wise (Inner) Dirichlet partitioner decoupling Label Skew from Quantity Skew."""

    name = "inner_dirichlet"

    def __init__(
        self,
        num_clients: int,
        alpha: float = 0.3,
        prior_scaled: bool = False,
        client_sizes: Optional[Sequence[int]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.alpha = float(alpha)
        self.prior_scaled = bool(prior_scaled)
        self.client_sizes = list(client_sizes) if client_sizes is not None else None

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if y is None:
            raise ValueError("InnerDirichletPartitioner requires labels y.")
        y = np.asarray(y, dtype=np.int64)
        n_samples = len(y)
        classes = np.unique(y)
        num_classes = len(classes)
        rng = self._rng()

        # Step 1: Lock client sizes
        if self.client_sizes is not None:
            target_sizes = np.asarray(self.client_sizes, dtype=np.int64)
            if len(target_sizes) != self.num_clients or int(target_sizes.sum()) != n_samples:
                raise ValueError("client_sizes must have length num_clients and sum to len(y).")
        else:
            base = n_samples // self.num_clients
            rem = n_samples % self.num_clients
            target_sizes = np.array(
                [base + (1 if k < rem else 0) for k in range(self.num_clients)],
                dtype=np.int64,
            )

        # Build shuffled pools per class
        pools = {
            int(c): list(rng.permutation(np.where(y == c)[0]))
            for c in classes
        }
        prior = np.array([len(pools[int(c)]) / n_samples for c in classes], dtype=np.float64)
        alpha_vec = self.alpha * prior if self.prior_scaled else np.full(num_classes, self.alpha)
        alpha_vec = np.maximum(alpha_vec, 1e-6)

        # Step 2: Sample client-wise target distributions q_k ~ Dir_C(alpha_vec)
        q_matrix = rng.dirichlet(alpha_vec, size=self.num_clients)  # (K, C)

        # Step 3: Allocate samples without replacement in randomized client order
        partitions: dict[int, list[int]] = {k: [] for k in range(self.num_clients)}
        client_order = rng.permutation(self.num_clients)

        for k in client_order:
            need = int(target_sizes[k])
            probs = q_matrix[k].copy()
            while need > 0:
                avail_mask = np.array([len(pools[int(c)]) > 0 for c in classes], dtype=bool)
                if not np.any(avail_mask):
                    break
                masked_probs = probs * avail_mask
                if masked_probs.sum() <= 0:
                    masked_probs = avail_mask.astype(np.float64)
                masked_probs /= masked_probs.sum()

                desired = rng.multinomial(need, masked_probs)
                allocated = 0
                for idx_c, c in enumerate(classes):
                    take = min(int(desired[idx_c]), len(pools[int(c)]))
                    if take > 0:
                        partitions[int(k)].extend(pools[int(c)][:take])
                        del pools[int(c)][:take]
                        allocated += take
                need -= allocated

        final_parts = {
            k: np.asarray(v, dtype=np.int64) for k, v in partitions.items()
        }
        return PartitionResult(
            partitions=final_parts,
            metadata={
                "strategy": self.name,
                "alpha": self.alpha,
                "prior_scaled": self.prior_scaled,
                "target_q": q_matrix,
            },
        )
