"""Flower server strategy stub for FedAWA.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedAWA.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedAWA(WeightedFedAvg):
    """Adaptive Optimization of Aggregation Weights using Client Vectors (CVPR 2025).

    TODO:
        Tối ưu trọng số lambda trên server bằng client vectors và cosine/alignment regularization.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Configure client training messages for ``server_round``."""
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate client updates according to FedAWA."""
        raise NotImplementedError(
            "FedAWA is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedAWA.pdf."
        )
