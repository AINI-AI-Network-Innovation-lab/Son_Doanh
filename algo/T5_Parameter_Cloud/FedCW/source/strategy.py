"""Flower Server strategy for FedCW.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedCW.pdf (Sec. 5, Eqs. 4-9, Alg. 1)
"""

import math
from typing import Iterable, Optional

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy.strategy_utils import sample_nodes

from common.strategy_base import WeightedFedAvg
from common.training import state_dict_l2_distance


class FedCW(WeightedFedAvg):
    """Client Selection with Adaptive Weight using Euclidean model divergence."""

    def __init__(
        self,
        alpha_init: float = 1.0,
        decay_lambda: float = 0.05,
        min_clients: int = 2,
        beta: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.alpha_init = float(alpha_init)
        self.decay_lambda = float(decay_lambda)
        self.min_clients = int(min_clients)
        self.beta = float(beta)
        self.current_global_sd: Optional[dict[str, torch.Tensor]] = None
        self.client_distances: dict[int, float] = {}

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Select all clients on round 1, then top-n_t by descending d_k on later rounds."""
        self.current_global_sd = {
            k: v.detach().cpu().clone()
            for k, v in arrays.to_torch_state_dict().items()
        }
        if self.fraction_train == 0.0:
            return []

        sample_nodes(grid, self.min_available_nodes, 1)
        available = sorted(int(nid) for nid in grid.get_node_ids())
        if not available:
            return []

        if server_round == 1:
            selected = available
        else:
            t_idx = server_round - 1
            alpha_t = self.alpha_init * math.exp(-self.decay_lambda * float(t_idx))
            target_n = math.ceil(len(available) * alpha_t)
            n_t = max(target_n, min(self.min_clients, len(available)))
            n_t = min(n_t, len(available))
            ranked = sorted(
                available,
                key=lambda nid: self.client_distances.get(nid, float("inf")),
                reverse=True,
            )
            selected = ranked[:n_t]

        config["server-round"] = server_round
        record = RecordDict(
            {self.arrayrecord_key: arrays, self.configrecord_key: config}
        )
        return self._construct_messages(record, selected, MessageType.TRAIN)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Record L2 divergences d_k and weight updates by n_k * exp(beta * d_norm)."""
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        local_sds = [
            msg.content["arrays"].to_torch_state_dict() for msg in valid_replies
        ]
        cids = [int(msg.metadata.src_node_id) for msg in valid_replies]
        sample_counts = np.array(
            [float(msg.content["metrics"][self.weighted_by_key]) for msg in valid_replies],
            dtype=np.float64,
        )

        ref_sd = self.current_global_sd
        if ref_sd is None:
            ref_sd = local_sds[0]

        dists = np.array(
            [state_dict_l2_distance(ref_sd, sd) for sd in local_sds],
            dtype=np.float64,
        )
        for cid, d_k in zip(cids, dists):
            self.client_distances[cid] = float(d_k)

        if server_round == 1:
            # Alg. 1 line 4: round 1 unweighted average w^1 = (1/N) sum w_k^0
            weights = [1.0 / len(valid_replies)] * len(valid_replies)
        else:
            d_max = float(np.max(dists))
            d_norm = dists / (d_max + 1e-12) if d_max > 1e-12 else np.zeros_like(dists)
            # Subtract max scaled exponent before exp() for strict overflow safety.
            scaled = self.beta * d_norm
            raw = sample_counts * np.exp(scaled - float(np.max(scaled)))
            total = float(np.sum(raw))
            weights = (
                (raw / total).tolist()
                if total > 0.0
                else [1.0 / len(valid_replies)] * len(valid_replies)
            )

        arrays, metrics = self.aggregate_weighted_replies(valid_replies, weights)
        if arrays is not None:
            self.current_global_sd = {
                k: v.detach().cpu().clone()
                for k, v in arrays.to_torch_state_dict().items()
            }
        return arrays, metrics
