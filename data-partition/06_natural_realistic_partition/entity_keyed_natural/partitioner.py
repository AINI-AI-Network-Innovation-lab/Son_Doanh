"""Group 06 (Natural / Realistic Partition): Entity-Keyed Natural Partitioner (FLamby / LEAF / FeTS++).

Formula:
    D_k = {(x, y) in D : entity_id(x) == k}

Supports optional FeTS++-style sub-splitting of oversized entities along the median
of a continuous domain covariate (e.g., tumor volume), increasing client granularity
while preserving real-world organic heterogeneity.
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


class EntityKeyedNaturalPartitioner(BasePartitioner):
    """Partitions samples strictly by physical entity ID (user, hospital, scanner)."""

    name = "entity_keyed_natural"

    def __init__(
        self,
        num_clients: int = 1,
        min_samples: int = 1,
        split_top_k_entities: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__(num_clients=max(1, num_clients), seed=seed)
        self.min_samples = int(min_samples)
        self.split_top_k_entities = int(split_top_k_entities)

    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        entity_ids: Optional[np.ndarray] = None,
        covariate: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        if entity_ids is None:
            raise ValueError("EntityKeyedNaturalPartitioner requires entity_ids.")
        entity_ids = np.asarray(entity_ids)
        unique_entities = np.unique(entity_ids)

        raw_groups: list[tuple[Any, np.ndarray]] = []
        for eid in unique_entities:
            idx = np.where(entity_ids == eid)[0].astype(np.int64)
            if len(idx) >= self.min_samples:
                raw_groups.append((eid, idx))

        # Sort descending by size to optionally apply FeTS++-style sub-splitting on top-k entities
        raw_groups.sort(key=lambda item: len(item[1]), reverse=True)

        partitions: dict[int, np.ndarray] = {}
        entity_lineage: dict[int, str] = {}
        cid = 0

        for rank, (eid, idx) in enumerate(raw_groups):
            if (
                rank < self.split_top_k_entities
                and covariate is not None
                and len(idx) >= 2 * self.min_samples
            ):
                cov_vals = np.asarray(covariate)[idx]
                med = float(np.median(cov_vals))
                low_idx = idx[cov_vals <= med]
                high_idx = idx[cov_vals > med]
                if len(low_idx) >= self.min_samples and len(high_idx) >= self.min_samples:
                    partitions[cid] = low_idx
                    entity_lineage[cid] = f"entity_{eid}_low"
                    cid += 1
                    partitions[cid] = high_idx
                    entity_lineage[cid] = f"entity_{eid}_high"
                    cid += 1
                    continue

            partitions[cid] = idx
            entity_lineage[cid] = f"entity_{eid}"
            cid += 1

        self.num_clients = len(partitions)
        return PartitionResult(
            partitions=partitions,
            metadata={
                "strategy": self.name,
                "num_original_entities": len(raw_groups),
                "split_top_k_entities": self.split_top_k_entities,
                "entity_lineage": entity_lineage,
            },
        )
