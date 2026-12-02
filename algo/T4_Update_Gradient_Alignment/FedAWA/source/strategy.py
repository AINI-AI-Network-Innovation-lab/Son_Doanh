"""Flower Server strategy for FedAWA.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedAWA.pdf (Eqs. 1-3, Alg. 1)
"""

from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg
from common.training import flatten_state_dict


class FedAWA(WeightedFedAvg):
    """Adaptive Optimization of Aggregation Weights using Client Vectors."""

    def __init__(
        self,
        awa_lr: float = 0.01,
        awa_steps: int = 20,
        reg_gamma: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.awa_lr = float(awa_lr)
        self.awa_steps = int(awa_steps)
        self.reg_gamma = float(reg_gamma)
        self.current_global_sd: Optional[dict[str, torch.Tensor]] = None

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Cache global parameters theta_g^t before dispatching local training."""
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
        """Optimize simplex weights lambda^t over client vectors tau_k^t (Eq. 3)."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        counts = torch.tensor(
            [float(msg.content["metrics"][self.weighted_by_key]) for msg in valid_replies],
            dtype=torch.float32,
        )
        lam0 = counts / counts.sum().clamp(min=1e-12)

        if self.current_global_sd is None:
            weights = lam0.tolist()
            arrays, metrics = self.aggregate_weighted_replies(valid_replies, weights)
            if arrays is not None:
                self.current_global_sd = {
                    k: v.detach().cpu().clone()
                    for k, v in arrays.to_torch_state_dict().items()
                }
            return arrays, metrics

        theta_g = flatten_state_dict(self.current_global_sd)
        thetas = torch.stack(
            [
                flatten_state_dict(msg.content["arrays"].to_torch_state_dict())
                for msg in valid_replies
            ],
            dim=0,
        )

        # Eq. (1) & Alg. 1 line 9: client vectors tau_k^t and supervisory global vector tau_g^t
        taus = thetas - theta_g.unsqueeze(0)
        tau_g = torch.sum(lam0.unsqueeze(1) * taus, dim=0)
        tau_dists = torch.norm(taus - tau_g.unsqueeze(0), p=2, dim=1)

        if len(valid_replies) == 1:
            weights = [1.0]
        else:
            z = torch.log(lam0.clamp(min=1e-12)).clone().detach().requires_grad_(True)
            optimizer = torch.optim.Adam([z], lr=self.awa_lr)
            for _ in range(max(1, self.awa_steps)):
                optimizer.zero_grad()
                lam = torch.softmax(z, dim=0)
                align_loss = torch.sum(lam * tau_dists)
                if self.reg_gamma != 0.0:
                    merged_theta = torch.matmul(lam, thetas)
                    cos_sim = F.cosine_similarity(
                        merged_theta.unsqueeze(0), theta_g.unsqueeze(0)
                    ).squeeze()
                    reg_loss = self.reg_gamma * (1.0 - cos_sim)
                    loss = align_loss + reg_loss
                else:
                    loss = align_loss
                loss.backward()
                optimizer.step()

            weights = torch.softmax(z.detach(), dim=0).cpu().tolist()

        arrays, metrics = self.aggregate_weighted_replies(valid_replies, weights)
        if arrays is not None:
            self.current_global_sd = {
                k: v.detach().cpu().clone()
                for k, v in arrays.to_torch_state_dict().items()
            }
        return arrays, metrics
