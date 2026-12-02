"""Flower server strategy stub for PMC-FL.

Reference PDF: Algorithm/Algorithm-Federated Learning/PMC-FL.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class PMCFL(WeightedFedAvg):
    """Prioritized Multi-Criteria Federated Learning aggregation.

    TODO:
        Chuẩn hóa từng tiêu chí về [0,1] có tổng = 1 và tính score ưu tiên f_m(c) = sum_i prod_{j<=i} c_j.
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
        """Aggregate client updates according to PMC-FL."""
        raise NotImplementedError(
            "PMC-FL is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/PMC-FL.pdf."
        )
