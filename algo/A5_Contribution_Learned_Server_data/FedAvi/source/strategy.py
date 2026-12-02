"""Flower server strategy stub for FedAvi.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedAvi.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedAvi(WeightedFedAvg):
    """Adaptive MAB client selection and reward-based model aggregation.

    TODO:
        Tính Cor_i, Con_i, reward R_i = alpha*Con_i - beta*Cor_i, chọn client theo UCB U_i và tổng hợp theo lambda_tune.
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
        """Aggregate client updates according to FedAvi."""
        raise NotImplementedError(
            "FedAvi is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedAvi.pdf."
        )
