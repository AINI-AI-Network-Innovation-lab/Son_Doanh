"""Flower server strategy stub for FedWAvg.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedWAvg1.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedWAvg(WeightedFedAvg):
    """Weighted Averaging Aggregation for Federated Adversarial Training via last-layer cosine similarity.

    TODO:
        Tính cosine similarity c_k giữa lớp cuối global g và client l_k; gán w_k = softmax(q * c_k).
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
        """Aggregate client updates according to FedWAvg."""
        raise NotImplementedError(
            "FedWAvg is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedWAvg1.pdf."
        )
