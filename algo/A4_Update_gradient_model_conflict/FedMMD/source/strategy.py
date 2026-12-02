"""Flower server strategy stub for FedMMD.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedMMD.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedMMD(WeightedFedAvg):
    """Maximum Mean Discrepancy alignment for Federated Learning.

    TODO:
        Tổng hợp mô hình toàn cục và điều phối tham số MMD.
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
        """Aggregate client updates according to FedMMD."""
        raise NotImplementedError(
            "FedMMD is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedMMD.pdf."
        )
