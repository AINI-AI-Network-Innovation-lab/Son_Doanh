"""Flower server strategy stub for FedImp.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedImp.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedImp(WeightedFedAvg):
    """Federated Impurity Weighting using local label entropy and temperature softmax.

    TODO:
        Tính trọng số psi_i = D_i * exp(S_i / tau) / sum_j(D_j * exp(S_j / tau)) và tổng hợp.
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
        """Aggregate client updates according to FedImp."""
        raise NotImplementedError(
            "FedImp is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedImp.pdf."
        )
