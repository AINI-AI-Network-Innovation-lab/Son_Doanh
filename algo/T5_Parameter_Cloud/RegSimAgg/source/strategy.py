"""Flower Server strategy for RegSimAgg.

Reference PDF: Algorithm/Algorithm-Federated Learning/RegSimAgg.pdf (Sec. 2.2, Eqs. 1-7, Alg. 1)
"""

import random
from typing import Iterable, Optional

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy.strategy_utils import sample_nodes

from common.strategy_base import WeightedFedAvg
from common.training import state_dict_l1_distance, weighted_state_dict_average


class RegSimAgg(WeightedFedAvg):
    """Regularized Similarity Weighted Aggregation with sliding-window collaborator selection."""

    def __init__(
        self,
        window_size: Optional[int] = None,
        reg_start_round: int = 10,
        reg_eps: float = 1e-5,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.window_size = int(window_size) if window_size and window_size > 0 else None
        self.reg_start_round = int(reg_start_round)
        self.reg_eps = float(reg_eps)
        self._rng = random.Random(int(seed))
        self._shuffled_queue: list[int] = []
        self.prev_params: dict[int, dict[str, torch.Tensor]] = {}

    def _next_sliding_window(self, available: list[int], k: int) -> list[int]:
        """Select ``k`` distinct collaborators via a reshuffling sliding window (Fig. 2)."""
        available_set = set(available)
        self._shuffled_queue = [nid for nid in self._shuffled_queue if nid in available_set]

        k = max(1, min(k, len(available)))
        selected: list[int] = []
        selected_set: set[int] = set()

        while len(selected) < k:
            if not self._shuffled_queue:
                pool = list(available)
                self._rng.shuffle(pool)
                self._shuffled_queue = pool
            nid = self._shuffled_queue.pop(0)
            if nid not in selected_set:
                selected.append(nid)
                selected_set.add(nid)
        return selected

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Configure next round using sliding-window collaborator selection (Fig. 2)."""
        if self.fraction_train == 0.0:
            return []

        sample_nodes(grid, self.min_available_nodes, 1)
        available = sorted(int(nid) for nid in grid.get_node_ids())
        if not available:
            return []

        if self.window_size is not None:
            k = max(self.min_train_nodes, min(self.window_size, len(available)))
        else:
            k = max(self.min_train_nodes, int(len(available) * self.fraction_train))
        node_ids = self._next_sliding_window(available, k)

        config["server-round"] = server_round
        record = RecordDict(
            {self.arrayrecord_key: arrays, self.configrecord_key: config}
        )
        return self._construct_messages(record, node_ids, MessageType.TRAIN)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate collaborator parameters via Eqs. (1)-(7) with round > reg_start_round reg."""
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

        # Eq. (1): unweighted mean p_hat
        p_hat = weighted_state_dict_average(local_sds, [1.0] * len(local_sds))

        # Eq. (2)-(3): inverse L1 distance similarity weights u_c
        l1_dists = np.array(
            [state_dict_l1_distance(sd, p_hat) for sd in local_sds],
            dtype=np.float64,
        )
        total_dist = float(np.sum(l1_dists))
        sim = total_dist / (l1_dists + max(self.reg_eps, 1e-12))
        sim_sum = float(np.sum(sim))
        u_weights = (
            sim / sim_sum if sim_sum > 0.0 else np.full(len(local_sds), 1.0 / len(local_sds))
        )

        # Eq. (4)-(5): sample-size weights v_c and combined normalized weights w_c
        v_sum = float(np.sum(sample_counts))
        v_weights = (
            sample_counts / v_sum
            if v_sum > 0.0
            else np.full(len(local_sds), 1.0 / len(local_sds))
        )
        combined = u_weights + v_weights
        w_weights = combined / max(float(np.sum(combined)), 1e-12)

        # Eq. (6): parameter-variation regularization for server_round > reg_start_round (default 10)
        if server_round > self.reg_start_round:
            eps = max(self.reg_eps, 1e-12)
            variations = []
            seen_vars = []
            for cid, sd in zip(cids, local_sds):
                if cid in self.prev_params:
                    var = state_dict_l1_distance(self.prev_params[cid], sd) + eps
                    variations.append(var)
                    seen_vars.append(var)
                else:
                    variations.append(None)

            if seen_vars:
                fallback_var = float(np.mean(seen_vars))
                var_arr = np.array(
                    [v if v is not None else fallback_var for v in variations],
                    dtype=np.float64,
                )
                w_weights = w_weights / var_arr
                w_weights = w_weights / max(float(np.sum(w_weights)), 1e-12)

        for cid, sd in zip(cids, local_sds):
            self.prev_params[cid] = {
                k: v.detach().cpu().clone() for k, v in sd.items()
            }

        return self.aggregate_weighted_replies(valid_replies, w_weights.tolist())
