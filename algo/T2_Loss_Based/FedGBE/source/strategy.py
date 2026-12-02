"""Flower Server strategy for FedGBE.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedGBE.pdf (Eqs. 18-20, Alg. 1)
"""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, Message, MetricRecord

from common.strategy_base import WeightedFedAvg


class FedGBE(WeightedFedAvg):
    """Generalization Bound Estimation weighting using inverse bound disagreement."""

    def __init__(self, gbe_eps: float = 1e-6, **kwargs) -> None:
        super().__init__(**kwargs)
        self.gbe_eps = float(gbe_eps)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate client updates weighted by (eta_j + eps)^{-1}."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        inv_disagreements: list[float] = []
        for msg in valid_replies:
            eta_j = max(0.0, float(msg.content["metrics"].get("bound_disagreement", 0.0)))
            inv_disagreements.append(1.0 / (eta_j + max(self.gbe_eps, 1e-12)))

        return self.aggregate_weighted_replies(valid_replies, inv_disagreements)
