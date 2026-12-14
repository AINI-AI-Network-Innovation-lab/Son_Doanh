"""Base interface for all Federated Learning data partitioners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class PartitionResult:
    """Standard container returned by every partitioner.

    Attributes:
        partitions: Mapping from client_id (int) to 1D array of sample indices
            (or feature column indices in Vertical FL / node IDs in Graph FL).
        metadata: Extra structured outputs (e.g., modified labels for Concept Shift,
            phase-wise splits for Temporal FL, column maps for VFL, subgraphs for Graph FL).
    """

    partitions: Dict[int, np.ndarray]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_clients(self) -> int:
        return len(self.partitions)

    def client_sizes(self) -> Dict[int, int]:
        return {cid: int(len(idx)) for cid, idx in self.partitions.items()}


class BasePartitioner(ABC):
    """Abstract base class defining the common API for all 12 Non-IID groups."""

    name: str = "base_partitioner"

    def __init__(self, num_clients: int, seed: int = 42) -> None:
        if num_clients < 1:
            raise ValueError(f"num_clients must be >= 1, got {num_clients}")
        self.num_clients = int(num_clients)
        self.seed = int(seed)

    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    @abstractmethod
    def partition(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> PartitionResult:
        """Partition dataset according to the strategy and return PartitionResult."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_clients={self.num_clients}, seed={self.seed})"
