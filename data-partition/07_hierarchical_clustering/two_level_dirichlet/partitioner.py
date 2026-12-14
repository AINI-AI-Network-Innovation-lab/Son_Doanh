"""Group 07 (Hierarchical & Client Clustering): Two-Level Hierarchical Dirichlet.

Formula (HierFAVG / Fed-BAC):
    Level 1 (Cloud -> M Edge Servers):  p^(edge)_c ~ Dir_M(alpha_server * 1_M)
    Level 2 (Edge m -> K_m Clients):    p^(client|m)_c ~ Dir_{K_m}(alpha_client * 1_{K_m})

Preserves both inter-edge heterogeneity and intra-edge heterogeneity (unlike flat
Dirichlet followed by random edge grouping, which cancels out inter-edge skew).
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


class TwoLevelHierarchicalDirichletPartitioner(BasePartitioner):
    """Two-level Cloud -> Edge -> Client Dirichlet partitioner."""

    name = "two_level_dirichlet"

    def __init__(
        self,
        num_edges: int = 3,
        clients_per_edge: int = 4,
        alpha_server: float = 0.3,
        alpha_client: float = 0.5,
        min_samples: int = 5,
        seed: int = 42,
    ) -> None:
        if num_edges < 2 or clients_per_edge < 1:
            raise ValueError("num_edges must be >= 2 and clients_per_edge >= 1.")
        super().__init__(num_clients=num_edges * clients_per_edge, seed=seed)
        self.num_edges = int(num_edges)
        self.clients_per_edge = int(clients_per_edge)
        self.alpha_server = float(alpha_server)
        self.alpha_client = float(alpha_client)
        self.min_samples = int(min_samples)

    @staticmethod
    def _dirichlet_split_indices(
        indices_by_class: Dict[int, np.ndarray],
        num_buckets: int,
        alpha: float,
        min_samples: int,
        rng: np.random.Generator,
        max_retries: int = 25,
    ) -> Dict[int, np.ndarray]:
        alpha_vec = np.full(num_buckets, alpha, dtype=np.float64)
        best: Dict[int, np.ndarray] = {}
        best_min = -1

        for _ in range(max_retries):
            buckets: Dict[int, List[int]] = {b: [] for b in range(num_buckets)}
            for _, cls_idx in indices_by_class.items():
                if len(cls_idx) == 0:
                    continue
                perm = rng.permutation(cls_idx)
                props = rng.dirichlet(alpha_vec)
                counts = rng.multinomial(len(perm), props)
                cursor = 0
                for b, cnt in enumerate(counts):
                    if cnt > 0:
                        buckets[b].extend(perm[cursor : cursor + int(cnt)].tolist())
                        cursor += int(cnt)
            candidate = {b: np.asarray(v, dtype=np.int64) for b, v in buckets.items()}
            cur_min = min(len(v) for v in candidate.values())
            if cur_min > best_min:
                best_min = cur_min
                best = candidate
            if cur_min >= min_samples:
                return candidate
        return best

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if y is None:
            raise ValueError("TwoLevelHierarchicalDirichletPartitioner requires labels y.")
        y = np.asarray(y, dtype=np.int64)
        classes = np.unique(y)
        rng = self._rng()

        # Level 1: Cloud -> M Edge Servers
        root_by_class = {int(c): np.where(y == c)[0] for c in classes}
        edge_partitions = self._dirichlet_split_indices(
            root_by_class,
            num_buckets=self.num_edges,
            alpha=self.alpha_server,
            min_samples=self.clients_per_edge * self.min_samples,
            rng=rng,
        )

        # Level 2: Each Edge Server m -> clients_per_edge Clients
        client_partitions: Dict[int, np.ndarray] = {}
        edge_to_clients: Dict[int, List[int]] = {}
        cid = 0
        for m in range(self.num_edges):
            edge_idx = edge_partitions[m]
            edge_by_class = {int(c): edge_idx[y[edge_idx] == c] for c in classes}
            sub = self._dirichlet_split_indices(
                edge_by_class,
                num_buckets=self.clients_per_edge,
                alpha=self.alpha_client,
                min_samples=self.min_samples,
                rng=rng,
            )
            edge_to_clients[m] = []
            for local_k in range(self.clients_per_edge):
                client_partitions[cid] = sub[local_k]
                edge_to_clients[m].append(cid)
                cid += 1

        return PartitionResult(
            partitions=client_partitions,
            metadata={
                "strategy": self.name,
                "alpha_server": self.alpha_server,
                "alpha_client": self.alpha_client,
                "edge_partitions": edge_partitions,
                "edge_to_clients": edge_to_clients,
            },
        )
