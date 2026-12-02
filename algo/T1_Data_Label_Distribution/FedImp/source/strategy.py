"""Flower Server strategy for FedImp.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedImp.pdf (Eqs. 5-7, Alg. 1)
"""

import math
from typing import Iterable, Optional

from flwr.app import ArrayRecord, Message, MetricRecord

from common.strategy_base import WeightedFedAvg


class FedImp(WeightedFedAvg):
    """Federated Impurity Weighting using local label entropy and temperature softmax."""

    def __init__(self, tau: float = 0.7, **kwargs) -> None:
        super().__init__(**kwargs)
        self.tau = float(tau)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate client updates using Eq. (7): psi_i propto |D_i| * exp(S_i / tau)."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        entropies = [
            float(msg.content["metrics"].get("label_entropy", 0.0))
            for msg in valid_replies
        ]
        sample_counts = [
            float(msg.content["metrics"][self.weighted_by_key])
            for msg in valid_replies
        ]

        # Shift by max entropy before exp() to avoid overflow when tau is small.
        s_max = max(entropies)
        tau = max(self.tau, 1e-12)
        weights = [
            n_i * math.exp((s_i - s_max) / tau)
            for n_i, s_i in zip(sample_counts, entropies)
        ]
        return self.aggregate_weighted_replies(valid_replies, weights)
