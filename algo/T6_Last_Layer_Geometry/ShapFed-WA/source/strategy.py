"""Flower server strategy stub for ShapFed-WA.

Reference PDF: Algorithm/Algorithm-Federated Learning/ShapFed-WA.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class ShapFedWA(WeightedFedAvg):
    """Shapley-value based Weighted Aggregation for Federated Learning.

    TODO:
        Ước lượng giá trị Shapley của từng client trên tập proxy validation tại server để gán trọng số.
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
        """Aggregate client updates according to ShapFed-WA."""
        raise NotImplementedError(
            "ShapFed-WA is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/ShapFed-WA.pdf."
        )
