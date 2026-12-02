"""Flower Server strategy for FedAAW.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedAAW.pdf (Eqs. 19-20, Alg. 1)
"""

from collections import defaultdict
from typing import Iterable, Optional

import numpy as np
from flwr.app import ArrayRecord, Message, MetricRecord

from common.strategy_base import WeightedFedAvg


class FedAAW(WeightedFedAvg):
    """Adaptive Aggregation Weights using running average pre-SGD gradient norm."""

    def __init__(
        self,
        beta: float = 0.01,
        gamma: float = 1.0,
        eps: float = 1e-8,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.client_counts: dict[int, int] = defaultdict(int)
        self.client_r: dict[int, float] = {}

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Update per-client running average R_k^t (Eq. 19) and apply Eq. (20) softmax."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        counts = [
            float(msg.content["metrics"][self.weighted_by_key])
            for msg in valid_replies
        ]
        total_samples = max(sum(counts), 1e-12)

        r_vals: list[float] = []
        for msg in valid_replies:
            cid = int(msg.metadata.src_node_id)
            g2 = max(0.0, float(msg.content["metrics"].get("grad_norm_sq", 0.0)))
            self.client_counts[cid] += 1
            c_k = self.client_counts[cid]
            if c_k == 1:
                self.client_r[cid] = g2
            else:
                prev_r = self.client_r[cid]
                self.client_r[cid] = (prev_r * (c_k - 1) + g2) / float(c_k)
            r_vals.append(self.client_r[cid])

        logits = np.array(
            [
                (n_k / total_samples) + self.beta / (r_k + max(self.eps, 1e-12)) - self.gamma
                for n_k, r_k in zip(counts, r_vals)
            ],
            dtype=np.float64,
        )
        # Shift logits before exp() for softmax overflow safety (Eq. 20).
        exp_q = np.exp(logits - np.max(logits))
        weights = (exp_q / np.sum(exp_q)).tolist()
        return self.aggregate_weighted_replies(valid_replies, weights)
