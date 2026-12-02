"""Flower server strategy stub for FedCW.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedCW.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedCW(WeightedFedAvg):
    """Client Selection with Adaptive Weight using Euclidean model divergence.

    TODO:
        Tính khoảng cách Euclidean d_i = ||w - w_i||_2, chọn top-n_t client và gán trọng số a_k ~ n_k * exp(beta * d_k).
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
        """Aggregate client updates according to FedCW."""
        raise NotImplementedError(
            "FedCW is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedCW.pdf."
        )
