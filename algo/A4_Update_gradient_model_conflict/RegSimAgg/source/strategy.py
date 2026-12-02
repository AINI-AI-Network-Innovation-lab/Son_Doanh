"""Flower server strategy stub for RegSimAgg.

Reference PDF: Algorithm/Algorithm-Federated Learning/RegSimAgg.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class RegSimAgg(WeightedFedAvg):
    """Regularized Similarity Aggregation with sliding-window client selection.

    TODO:
        Chọn client theo cửa sổ trượt và tính trọng số tổng hợp có điều chuẩn theo độ tương đồng.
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
        """Aggregate client updates according to RegSimAgg."""
        raise NotImplementedError(
            "RegSimAgg is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/RegSimAgg.pdf."
        )
