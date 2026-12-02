"""Flower server strategy stub for FedMGDA+.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedMGDA+.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedMGDAPlus(WeightedFedAvg):
    """Multi-objective optimization FL with normalized gradients and epsilon simplex constraint.

    TODO:
        Chuẩn hóa g_i -> g_i / ||g_i||_2, giải QP min ||sum lambda_i g_bar_i||^2 với ||lambda - lambda_0||_inf <= eps.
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
        """Aggregate client updates according to FedMGDA+."""
        raise NotImplementedError(
            "FedMGDA+ is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedMGDA+.pdf."
        )
