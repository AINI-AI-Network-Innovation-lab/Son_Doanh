"""Flower server strategy stub for FedLA.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedLA.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedLA(WeightedFedAvg):
    """Label-Aware Aggregation weighting clients by per-label sample coverage.

    TODO:
        Tính theta(c_i, l_j) = S(c_i, l_j) / S(l_j), cộng dồn theo nhãn và chuẩn hóa.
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
        """Aggregate client updates according to FedLA."""
        raise NotImplementedError(
            "FedLA is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedLA.pdf."
        )
