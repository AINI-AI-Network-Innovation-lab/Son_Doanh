"""Group 09 (Vertical FL & FTL): Feature-Importance Vertical Column Splitter (VertiBench).

Formula (Wu et al., 2024 - VertiBench):
    F = Union_{k=1..M} F_k (disjoint feature columns across M parties, shared sample IDs).
    Target importance shares p ~ Dir_M(alpha * 1_M); columns are allocated to match
    each party's target feature-importance share rather than naive uniform random split.
    Party 0 acts as the Active Party holding the ground-truth label column y.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.base import BasePartitioner, PartitionResult


def _compute_feature_importance(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Compute non-negative feature importance scores (MI if sklearn available, else |corr|)."""
    try:
        from sklearn.feature_selection import mutual_info_classif

        scores = mutual_info_classif(X, y, random_state=seed)
        scores = np.maximum(scores, 1e-4)
        return scores / scores.sum()
    except ImportError:
        y_f = y.astype(np.float64)
        y_c = y_f - y_f.mean()
        y_norm = float(np.linalg.norm(y_c)) + 1e-12
        scores = np.zeros(X.shape[1], dtype=np.float64)
        for j in range(X.shape[1]):
            col = X[:, j].astype(np.float64)
            col_c = col - col.mean()
            denom = (float(np.linalg.norm(col_c)) + 1e-12) * y_norm
            scores[j] = abs(float(np.dot(col_c, y_c)) / denom)
        scores = np.maximum(scores, 1e-4)
        return scores / scores.sum()


class VerticalImportancePartitioner(BasePartitioner):
    """Vertical FL column splitter with Dirichlet-controlled feature importance skew."""

    name = "shapley_importance_vfl"

    def __init__(
        self,
        num_clients: int = 4,
        alpha: float = 0.5,
        active_party_id: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.alpha = float(alpha)
        self.active_party_id = int(active_party_id)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if X is None or y is None:
            raise ValueError("VerticalImportancePartitioner requires both X and y.")
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n_features = X.shape[1]
        if n_features < self.num_clients:
            raise ValueError(f"n_features ({n_features}) < num_clients ({self.num_clients})")

        rng = self._rng()
        feat_imp = _compute_feature_importance(X, y, seed=self.seed)
        target_shares = rng.dirichlet(np.full(self.num_clients, self.alpha, dtype=np.float64))

        # Greedy importance-matching allocation (guarantee >= 1 feature per party first)
        party_cols: Dict[int, List[int]] = {m: [] for m in range(self.num_clients)}
        party_imp = np.zeros(self.num_clients, dtype=np.float64)
        sorted_feats = np.argsort(feat_imp)[::-1]

        for idx_pos, feat_j in enumerate(sorted_feats):
            if idx_pos < self.num_clients:
                # Assign highest-deficit empty party first so every party gets >= 1 feature
                empty_parties = [m for m in range(self.num_clients) if len(party_cols[m]) == 0]
                best_party = max(empty_parties, key=lambda m: target_shares[m])
            else:
                deficits = target_shares - party_imp
                best_party = int(np.argmax(deficits))
            party_cols[best_party].append(int(feat_j))
            party_imp[best_party] += float(feat_imp[feat_j])

        # In Vertical FL, partitions map party_id -> assigned feature column indices
        partitions = {
            m: np.asarray(sorted(cols), dtype=np.int64) for m, cols in party_cols.items()
        }
        return PartitionResult(
            partitions=partitions,
            metadata={
                "strategy": self.name,
                "partition_axis": "columns",
                "active_party_id": self.active_party_id,
                "feature_importance": feat_imp,
                "target_importance_shares": target_shares,
                "achieved_importance_shares": party_imp,
                "importance_cv": float(np.std(party_imp) / (np.mean(party_imp) + 1e-12)),
            },
        )
