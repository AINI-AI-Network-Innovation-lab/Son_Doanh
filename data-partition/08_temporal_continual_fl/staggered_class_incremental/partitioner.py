"""Group 08 (Temporal / Online / Continual FL): Staggered Class-Incremental Partitioner.

Formula (GLFC / FedWeIT / FedDrift):
    P_k^(t)(x, y) != P_k^(t + Delta_t)(x, y) across T sequential phases.

Splits global classes into T disjoint phase task groups, distributes each phase's
samples across clients via Dirichlet(alpha), and activates new classes in a staggered
or sequential schedule to simulate Federated Class-Incremental Learning (FCIL)
and Catastrophic Forgetting.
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


class StaggeredClassIncrementalPartitioner(BasePartitioner):
    """Temporal Class-Incremental FL partitioner with T phases and client drift."""

    name = "staggered_class_incremental"

    def __init__(
        self,
        num_clients: int = 10,
        num_phases: int = 5,
        alpha: float = 0.5,
        active_client_ratio: float = 0.8,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        if num_phases < 2:
            raise ValueError(f"num_phases must be >= 2, got {num_phases}")
        self.num_phases = int(num_phases)
        self.alpha = float(alpha)
        self.active_client_ratio = float(active_client_ratio)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if y is None:
            raise ValueError("StaggeredClassIncrementalPartitioner requires labels y.")
        y = np.asarray(y, dtype=np.int64)
        classes = np.unique(y)
        if len(classes) < self.num_phases:
            raise ValueError("Number of unique classes must be >= num_phases.")
        rng = self._rng()

        # Split classes into T sequential task groups
        shuffled_classes = rng.permutation(classes)
        phase_class_groups = [
            arr.astype(np.int64).tolist()
            for arr in np.array_split(shuffled_classes, self.num_phases)
        ]

        phase_partitions: Dict[int, Dict[int, np.ndarray]] = {}
        cumulative_per_client: Dict[int, List[int]] = {k: [] for k in range(self.num_clients)}
        n_active = max(2, int(round(self.num_clients * self.active_client_ratio)))

        for t, cls_group in enumerate(phase_class_groups):
            active_clients = np.sort(rng.choice(self.num_clients, size=n_active, replace=False))
            t_buckets: Dict[int, List[int]] = {k: [] for k in range(self.num_clients)}
            alpha_vec = np.full(len(active_clients), self.alpha, dtype=np.float64)

            for c in cls_group:
                idx_c = rng.permutation(np.where(y == c)[0])
                props = rng.dirichlet(alpha_vec)
                counts = rng.multinomial(len(idx_c), props)
                cursor = 0
                for pos, cnt in enumerate(counts):
                    if cnt > 0:
                        cid = int(active_clients[pos])
                        slice_idx = idx_c[cursor : cursor + int(cnt)].tolist()
                        t_buckets[cid].extend(slice_idx)
                        cumulative_per_client[cid].extend(slice_idx)
                        cursor += int(cnt)

            phase_partitions[t] = {
                cid: np.asarray(v, dtype=np.int64) for cid, v in t_buckets.items()
            }

        # Top-level partitions represent cumulative samples per client across all T phases
        cumulative_partitions = {
            cid: np.asarray(v, dtype=np.int64) for cid, v in cumulative_per_client.items()
        }

        return PartitionResult(
            partitions=cumulative_partitions,
            metadata={
                "strategy": self.name,
                "num_phases": self.num_phases,
                "phase_class_groups": phase_class_groups,
                "phase_partitions": phase_partitions,
            },
        )
