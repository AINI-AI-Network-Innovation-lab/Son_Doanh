"""Flower server strategy stub for FedEmerge.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedEmerge.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedEmerge(WeightedFedAvg):
    """Entropy-Guided Federated Learning aggregation prioritizing high-entropy clients.

    TODO:
        Tính trọng số p_{i,t} = (H_i + eps) / sum_j(H_j + eps) và tổng hợp mô hình.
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
        """Aggregate client updates according to FedEmerge."""
        raise NotImplementedError(
            "FedEmerge is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedEmerge.pdf."
        )
