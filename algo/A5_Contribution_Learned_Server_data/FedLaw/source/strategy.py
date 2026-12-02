"""Flower server strategy stub for FedLaw.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedLaw.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedLaw(WeightedFedAvg):
    """Learned Aggregation Weights using server proxy validation dataset.

    TODO:
        Tối ưu trọng số gamma & lambda trên tập proxy validation tại server để cực tiểu loss toàn cục.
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
        """Aggregate client updates according to FedLaw."""
        raise NotImplementedError(
            "FedLaw is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedLaw.pdf."
        )
