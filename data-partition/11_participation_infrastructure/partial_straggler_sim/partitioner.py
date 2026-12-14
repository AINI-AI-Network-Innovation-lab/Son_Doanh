"""Group 11 (Participation & Infrastructure): Partial Participation & Straggler Simulator.

Formula (FedProx / FedScale):
    P_tilde^(t)(x, y) = sum_{k in S_t} w_k^(t) P_k(x, y)

Wraps a Non-IID client pool and simulates round-by-round partial participation
(fraction C = k_r) plus heterogeneous straggler behavior (fraction of slow devices
executing partial epochs E_k^(t) < E or dropping out with dropout_prob).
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
from shared.metrics import hellinger_distance


class PartialStragglerPartitioner(BasePartitioner):
    """Simulates partial participation & straggler-induced effective distribution drift."""

    name = "partial_straggler_sim"

    def __init__(
        self,
        num_clients: int = 20,
        alpha: float = 0.2,
        participation_rate: float = 0.2,
        straggler_rate: float = 0.5,
        dropout_prob: float = 0.3,
        max_local_epochs: int = 5,
        num_rounds: int = 10,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        self.alpha = float(alpha)
        self.participation_rate = float(participation_rate)
        self.straggler_rate = float(straggler_rate)
        self.dropout_prob = float(dropout_prob)
        self.max_local_epochs = int(max_local_epochs)
        self.num_rounds = int(num_rounds)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        base_partitions: Optional[Dict[int, np.ndarray]] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if y is None:
            raise ValueError("PartialStragglerPartitioner requires labels y.")
        y = np.asarray(y, dtype=np.int64)
        classes = np.unique(y)
        num_classes = int(classes.max()) + 1
        rng = self._rng()

        # Build base Non-IID partitions if not supplied
        if base_partitions is None:
            buckets: Dict[int, List[int]] = {k: [] for k in range(self.num_clients)}
            alpha_vec = np.full(self.num_clients, self.alpha, dtype=np.float64)
            for c in classes:
                idx_c = rng.permutation(np.where(y == c)[0])
                counts = rng.multinomial(len(idx_c), rng.dirichlet(alpha_vec))
                cur = 0
                for cid, cnt in enumerate(counts):
                    if cnt > 0:
                        buckets[cid].extend(idx_c[cur : cur + int(cnt)].tolist())
                        cur += int(cnt)
            partitions = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}
        else:
            partitions = {int(k): np.asarray(v, dtype=np.int64) for k, v in base_partitions.items()}
            self.num_clients = len(partitions)

        global_counts = np.bincount(y, minlength=num_classes).astype(np.float64)
        global_prior = global_counts / global_counts.sum()

        # Simulate T rounds of partial participation + stragglers
        n_select = max(1, int(round(self.num_clients * self.participation_rate)))
        round_schedules: List[Dict[str, Any]] = []
        round_effective_hds: List[float] = []

        for t in range(self.num_rounds):
            selected = rng.choice(self.num_clients, size=n_select, replace=False)
            active_clients: List[int] = []
            local_epochs: Dict[int, int] = {}
            eff_counts = np.zeros(num_classes, dtype=np.float64)

            for cid in selected:
                cid_int = int(cid)
                is_straggler = rng.random() < self.straggler_rate
                if is_straggler and (rng.random() < self.dropout_prob):
                    continue  # Dropped due to timeout / unstable mobile network
                e_k = (
                    int(rng.integers(1, max(2, self.max_local_epochs)))
                    if is_straggler
                    else self.max_local_epochs
                )
                active_clients.append(cid_int)
                local_epochs[cid_int] = e_k
                idx = partitions[cid_int]
                if len(idx) > 0:
                    eff_counts += np.bincount(y[idx], minlength=num_classes) * (e_k / self.max_local_epochs)

            if eff_counts.sum() > 0:
                eff_dist = eff_counts / eff_counts.sum()
                r_hd = hellinger_distance(eff_dist, global_prior)
            else:
                r_hd = 1.0
            round_effective_hds.append(r_hd)
            round_schedules.append(
                {
                    "round": t,
                    "selected": [int(c) for c in selected],
                    "completed": active_clients,
                    "local_epochs": local_epochs,
                    "effective_hd": r_hd,
                }
            )

        return PartitionResult(
            partitions=partitions,
            metadata={
                "strategy": self.name,
                "participation_rate": self.participation_rate,
                "straggler_rate": self.straggler_rate,
                "round_schedules": round_schedules,
                "mean_round_effective_hd": float(np.mean(round_effective_hds)),
                "max_round_effective_hd": float(np.max(round_effective_hds)),
            },
        )
