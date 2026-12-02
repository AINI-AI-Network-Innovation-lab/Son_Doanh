"""Flower server strategy stub for FedAWARE.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedAWARE.pdf
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg


class FedAWARE(WeightedFedAvg):
    """Federated Adaptive Weighted AggREgator via moving-averaged updates and Frank-Wolfe min-norm.

    TODO:
        Cập nhật momentum m_i^t = (1-alpha)m_i^{t-1} + alpha*g_i^t và giải min ||sum lambda_i m_i^t||^2 bằng Frank-Wolfe.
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
        """Aggregate client updates according to FedAWARE."""
        raise NotImplementedError(
            "FedAWARE is scaffolded only. Implement aggregate_train() per "
            "Algorithm/Algorithm-Federated Learning/FedAWARE.pdf."
        )
