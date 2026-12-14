"""Group 05 (Concept Shift / Drift): Cluster-wise Label Swapping (CFL / IFCA).

Formula:
    P_i(x) ~= P_j(x),  but  P_i(y | x) != P_j(y | x).

Clients are partitioned into M concept clusters. Cluster 0 keeps original labels;
each subsequent cluster m applies a deterministic cyclic/paired permutation pi_m(y)
on a configurable subset of classes, creating direct conditional concept conflict.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.base import BasePartitioner, PartitionResult


class ClusterLabelSwappingPartitioner(BasePartitioner):
    """Concept Shift partitioner via M client clusters with distinct label mappings."""

    name = "cluster_label_swapping"

    def __init__(
        self,
        num_clients: int,
        num_clusters: int = 3,
        num_swapped_pairs: int = 2,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=num_clients, seed=seed)
        if num_clusters < 2:
            raise ValueError(f"num_clusters must be >= 2, got {num_clusters}")
        self.num_clusters = int(num_clusters)
        self.num_swapped_pairs = int(num_swapped_pairs)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if y is None:
            raise ValueError("ClusterLabelSwappingPartitioner requires labels y.")
        y = np.asarray(y, dtype=np.int64)
        n_samples = len(y)
        classes = np.unique(y)
        num_classes = len(classes)
        rng = self._rng()

        # Step 1: Balanced IID split so P_i(x) ~= P_j(x)
        indices = rng.permutation(n_samples).astype(np.int64)
        splits = np.array_split(indices, self.num_clients)
        partitions = {cid: split.astype(np.int64) for cid, split in enumerate(splits)}

        # Step 2: Build M distinct label permutations pi_m
        cluster_maps: Dict[int, Dict[int, int]] = {}
        identity_map = {int(c): int(c) for c in classes}
        cluster_maps[0] = identity_map

        max_pairs = min(self.num_swapped_pairs, num_classes // 2)
        for m in range(1, self.num_clusters):
            perm_map = identity_map.copy()
            shifted = np.roll(classes, shift=m)
            for p_idx in range(max_pairs):
                a = int(shifted[2 * p_idx])
                b = int(shifted[2 * p_idx + 1])
                perm_map[a], perm_map[b] = b, a
            cluster_maps[m] = perm_map

        # Step 3: Assign each client to a concept cluster and transform local labels
        client_cluster: Dict[int, int] = {}
        client_labels: Dict[int, np.ndarray] = {}
        changed_ratios = []

        for cid, idx in partitions.items():
            m = cid % self.num_clusters
            client_cluster[cid] = m
            mapping = cluster_maps[m]
            y_orig = y[idx]
            y_mod = np.array([mapping[int(lbl)] for lbl in y_orig], dtype=np.int64)
            client_labels[cid] = y_mod
            changed_ratios.append(float(np.mean(y_mod != y_orig)))

        return PartitionResult(
            partitions=partitions,
            metadata={
                "strategy": self.name,
                "num_clusters": self.num_clusters,
                "client_cluster": client_cluster,
                "cluster_maps": cluster_maps,
                "client_labels": client_labels,
                "mean_label_conflict_rate": float(np.mean(changed_ratios)),
            },
        )
