"""Group 10 (Optimization / OT / Mixed-Skew): Dirichlet-Sinkhorn (IPF / DSCA 2026).

Formula (Sinkhorn-Knopp Iterative Proportional Fitting):
    1. Draw raw count proposal M_{c,k} from Dir_K(alpha * 1_K) per class c.
    2. Alternate row normalization (match exact class counts N_c) and
       column normalization (match exact target client sizes N / K):
           M_{c,k} <- M_{c,k} * N_c / sum_j M_{c,j}
           M_{c,k} <- M_{c,k} * T_k / sum_i M_{i,k}
    3. Integer-round while preserving BOTH exact row sums and column sums.

Eliminates BOTH accidental Quantity Skew (CV = 0) AND self_balancing class-order bias
while utilizing 100% of dataset samples.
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


def _exact_biproportional_round(
    M: np.ndarray, row_targets: np.ndarray, col_targets: np.ndarray
) -> np.ndarray:
    """Round non-negative float matrix M to integers preserving exact row & column sums."""
    C, K = M.shape
    M_int = np.floor(M).astype(np.int64)
    frac = M - M_int
    row_def = row_targets - M_int.sum(axis=1)
    col_def = col_targets - M_int.sum(axis=0)

    # Greedily fill largest fractional remainders where both row and col still need mass
    order = np.argsort(frac, axis=None)[::-1]
    for flat_idx in order:
        r, c = divmod(int(flat_idx), K)
        if row_def[r] > 0 and col_def[c] > 0:
            M_int[r, c] += 1
            row_def[r] -= 1
            col_def[c] -= 1

    # Fallback: resolve any residual 1-unit mismatch deterministically
    while row_def.sum() > 0:
        r = int(np.argmax(row_def))
        c = int(np.argmax(col_def))
        M_int[r, c] += 1
        row_def[r] -= 1
        col_def[c] -= 1

    return M_int


class DirichletSinkhornPartitioner(BasePartitioner):
    """Optimal-Transport Sinkhorn IPF partitioner for exact equal-size Label Skew."""

    name = "dirichlet_sinkhorn"

    def __init__(
        self,
        num_clients: int,
        alpha: float = 0.2,
        max_iter: int = 50,
        tol: float = 1e-6,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if y is None:
            raise ValueError("DirichletSinkhornPartitioner requires labels y.")
        y = np.asarray(y, dtype=np.int64)
        n_samples = len(y)
        classes = np.unique(y)
        C = len(classes)
        K = self.num_clients
        rng = self._rng()

        class_pools = {int(c): rng.permutation(np.where(y == c)[0]) for c in classes}
        row_targets = np.array([len(class_pools[int(c)]) for c in classes], dtype=np.int64)
        base = n_samples // K
        rem = n_samples % K
        col_targets = np.array(
            [base + (1 if k < rem else 0) for k in range(K)], dtype=np.int64
        )

        # Initialize positive proposal matrix M (C x K)
        M = np.zeros((C, K), dtype=np.float64)
        alpha_vec = np.full(K, self.alpha, dtype=np.float64)
        for r in range(C):
            M[r] = rng.dirichlet(alpha_vec) * row_targets[r]
        M = np.maximum(M, 1e-12)

        # Sinkhorn-Knopp IPF alternating row & column normalization
        iters_used = 0
        for it in range(1, self.max_iter + 1):
            iters_used = it
            M *= (row_targets / M.sum(axis=1))[:, None]
            M *= (col_targets / M.sum(axis=0))[None, :]
            row_err = float(np.max(np.abs(M.sum(axis=1) - row_targets)))
            col_err = float(np.max(np.abs(M.sum(axis=0) - col_targets)))
            if max(row_err, col_err) < self.tol:
                break

        counts_mat = _exact_biproportional_round(M, row_targets, col_targets)

        partitions_list: dict[int, list[int]] = {k: [] for k in range(K)}
        for r, c in enumerate(classes):
            pool = class_pools[int(c)]
            cursor = 0
            for k in range(K):
                cnt = int(counts_mat[r, k])
                if cnt > 0:
                    partitions_list[k].extend(pool[cursor : cursor + cnt].tolist())
                    cursor += cnt

        partitions = {
            k: np.asarray(v, dtype=np.int64) for k, v in partitions_list.items()
        }
        return PartitionResult(
            partitions=partitions,
            metadata={
                "strategy": self.name,
                "alpha": self.alpha,
                "sinkhorn_iters": iters_used,
                "count_matrix": counts_mat,
            },
        )
