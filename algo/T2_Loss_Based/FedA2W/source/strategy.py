"""Flower server strategy stub for FedA2W.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedA2W.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedA2W(WeightedFedAvg):
    """Adaptive Aggregation with Weighted Loss Proximity to central loss tendency.

    TODO:
        Tính skewness của {l_i}; chọn cv = mean nếu |sk|<1 else median; d_i = ||l_i - cv||_2; w_i = exp(-pf * d_i).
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
        """Aggregate client updates according to FedA2W."""
        raise NotImplementedError(
            "FedA2W is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedA2W.pdf."
        )
