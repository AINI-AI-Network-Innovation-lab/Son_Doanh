"""Flower Server strategy for ShapFed-WA.

Reference PDF: Algorithm/Algorithm-Federated Learning/ShapFed-WA.pdf (Sec. 4.1-4.2, Alg. 1, Eqs. 5-7)
"""

from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg
from common.training import find_last_linear_weight_key


class ShapFedWA(WeightedFedAvg):
    """Class-Specific Shapley Value (CSSV) Weighted Aggregation on final classifier layer."""

    def __init__(self, mu: float = 0.2, **kwargs) -> None:
        super().__init__(**kwargs)
        self.mu = float(mu)
        self.current_global_sd: Optional[dict[str, torch.Tensor]] = None
        self.gamma_ema: dict[int, np.ndarray] = {}

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Cache global parameters w^t before dispatching local training."""
        self.current_global_sd = {
            k: v.detach().cpu().clone()
            for k, v in arrays.to_torch_state_dict().items()
        }
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Compute CSSV cosine similarities on last linear weight rows and aggregate via Eq. (7)."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        local_sds = [
            msg.content["arrays"].to_torch_state_dict() for msg in valid_replies
        ]
        cids = [int(msg.metadata.src_node_id) for msg in valid_replies]
        head_key = find_last_linear_weight_key(local_sds[0])

        # Extract per-client last-layer update matrices (M classes x P hidden features).
        # Note PyTorch nn.Linear.weight has shape (M, P), so row j corresponds to class j.
        client_heads: list[torch.Tensor] = []
        for sd in local_sds:
            w_local = sd[head_key].detach().float().cpu()
            if self.current_global_sd is not None and head_key in self.current_global_sd:
                w_glob = self.current_global_sd[head_key].detach().float().cpu()
                client_heads.append(w_local - w_glob)
            else:
                client_heads.append(w_local)

        head_mean = torch.stack(client_heads, dim=0).mean(dim=0)
        head_mean_norms = torch.norm(head_mean, p=2, dim=1)
        num_classes = head_mean.shape[0]

        weights: list[float] = []
        for cid, head_i in zip(cids, client_heads):
            head_i_norms = torch.norm(head_i, p=2, dim=1)
            valid_mask = (head_i_norms >= 1e-12) & (head_mean_norms >= 1e-12)
            cssv = np.zeros(num_classes, dtype=np.float64)
            if torch.any(valid_mask):
                cos_vals = F.cosine_similarity(
                    head_i[valid_mask], head_mean[valid_mask], dim=1
                )
                cssv[valid_mask.numpy()] = cos_vals.numpy().astype(np.float64)

            if cid not in self.gamma_ema:
                self.gamma_ema[cid] = cssv
            else:
                self.gamma_ema[cid] = (
                    self.mu * self.gamma_ema[cid] + (1.0 - self.mu) * cssv
                )

            # Eq. (6): gamma_i = (1 / M) * sum_j ((1 + Gamma_{i,j}) / 2)
            gamma_i = float(np.mean(0.5 * (1.0 + self.gamma_ema[cid])))
            weights.append(max(gamma_i, 0.0))

        arrays, metrics = self.aggregate_weighted_replies(valid_replies, weights)
        if arrays is not None:
            self.current_global_sd = {
                k: v.detach().cpu().clone()
                for k, v in arrays.to_torch_state_dict().items()
            }
        return arrays, metrics
