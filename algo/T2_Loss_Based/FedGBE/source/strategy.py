"""Flower server strategy stub for FedGBE.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedGBE.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedGBE(WeightedFedAvg):
    """Generalization Bound Estimation weighting using 1st/2nd loss moments.

    TODO:
        Gán trọng số tỷ lệ nghịch với độ chênh lệch cận khái quát hóa giữa các client.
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
        """Aggregate client updates according to FedGBE."""
        raise NotImplementedError(
            "FedGBE is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedGBE.pdf."
        )
