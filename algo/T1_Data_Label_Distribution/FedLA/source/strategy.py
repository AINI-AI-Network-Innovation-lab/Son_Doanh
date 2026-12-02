"""Flower Server strategy for FedLA.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedLA.pdf (Sec. III.A, Alg. 1)
"""

from typing import Iterable, Optional

import numpy as np
from flwr.app import ArrayRecord, Message, MetricRecord

from common.strategy_base import WeightedFedAvg


class FedLA(WeightedFedAvg):
    """Label-Aware Aggregation weighting clients by per-label sample share."""

    def __init__(self, num_classes: int = 10, **kwargs) -> None:
        super().__init__(**kwargs)
        self.num_classes = int(num_classes)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate updates by summing per-label client shares across present labels."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        count_rows: list[np.ndarray] = []
        for msg in valid_replies:
            raw_counts = msg.content["metrics"].get("label_counts")
            if raw_counts is None:
                row = np.ones(self.num_classes, dtype=np.float64)
            else:
                row = np.asarray(list(raw_counts), dtype=np.float64)
            count_rows.append(row)

        counts = np.vstack(count_rows)
        label_totals = counts.sum(axis=0)
        present_mask = label_totals > 0.0

        if not np.any(present_mask):
            weights = [
                float(msg.content["metrics"][self.weighted_by_key])
                for msg in valid_replies
            ]
        else:
            # W(c_i) = sum_{j: S(l_j) > 0} S(c_i, l_j) / S(l_j), then normalize
            per_label_share = counts[:, present_mask] / label_totals[present_mask]
            raw_scores = per_label_share.sum(axis=1)
            total_score = float(raw_scores.sum())
            if total_score <= 0.0:
                weights = [1.0 / len(valid_replies)] * len(valid_replies)
            else:
                weights = (raw_scores / total_score).tolist()

        return self.aggregate_weighted_replies(valid_replies, weights)
