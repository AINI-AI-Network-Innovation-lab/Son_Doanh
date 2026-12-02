"""Flower server strategy stub for FedDAWA.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedDAWA.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedDAWA(WeightedFedAvg):
    """Federated Dual Adaptive Weight Aggregation combining data quantity and validation loss.

    TODO:
        Tính P_k = N_k / N_total, Q_k = (1/(L_k+eps)) / sum(...), alpha_k = beta*P_k + (1-beta)*Q_k.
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
        """Aggregate client updates according to FedDAWA."""
        raise NotImplementedError(
            "FedDAWA is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedDAWA.pdf."
        )
