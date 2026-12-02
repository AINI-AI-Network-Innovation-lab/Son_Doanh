"""Flower server strategy stub for SimProx.

Reference PDF: Algorithm/Algorithm-Federated Learning/SimProx.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class SimProx(WeightedFedAvg):
    """Similarity + Proximal gradient norm aggregation.

    TODO:
        Xây dựng ma trận tương đồng Gaussian + Cosine giữa các cặp client và kết hợp proximal norm.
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
        """Aggregate client updates according to SimProx."""
        raise NotImplementedError(
            "SimProx is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/SimProx.pdf."
        )
