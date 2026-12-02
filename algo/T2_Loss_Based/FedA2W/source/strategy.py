"""Flower Server strategy for FedA2W.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedA2W.pdf (Sec. 3, Alg. 1)
"""

from typing import Iterable, Optional

import numpy as np
from flwr.app import ArrayRecord, Message, MetricRecord
from scipy.stats import skew

from common.strategy_base import WeightedFedAvg


class FedA2W(WeightedFedAvg):
    """Adaptive Aggregation with Weighted Loss Proximity to central loss tendency."""

    def __init__(
        self, push_factor: float = 1.0, skew_threshold: float = 1.0, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.push_factor = float(push_factor)
        self.skew_threshold = float(skew_threshold)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Select central tendency by loss skewness, then weight by exp(-pf * |l_i - cv|)."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        losses = np.array(
            [float(msg.content["metrics"]["train_loss"]) for msg in valid_replies],
            dtype=np.float64,
        )

        # Require |S_t| >= 3 for skewness check; fall back to robust median otherwise.
        if losses.size < 3:
            cv = float(np.median(losses))
        elif float(np.std(losses)) < 1e-12:
            cv = float(np.mean(losses))
        else:
            sk = float(skew(losses, bias=True))
            if abs(sk) < self.skew_threshold:
                cv = float(np.mean(losses))
            else:
                cv = float(np.median(losses))

        distances = np.abs(losses - cv)
        raw_weights = np.exp(-self.push_factor * distances)
        return self.aggregate_weighted_replies(valid_replies, raw_weights.tolist())
