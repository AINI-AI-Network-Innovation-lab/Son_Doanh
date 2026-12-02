"""Flower Server strategy for FedMGDA+.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedMGDA+.pdf (Sec. 3, Eq. 14, Alg. 1)
"""

from typing import Iterable, Optional

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from scipy.optimize import minimize

from common.strategy_base import WeightedFedAvg
from common.training import apply_flat_update, flatten_state_dict


class FedMGDAPlus(WeightedFedAvg):
    """Multi-Objective Gradient Descent Aggregation with normalized pseudo-gradients."""

    def __init__(
        self,
        epsilon: float = 0.5,
        server_lr: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.epsilon = float(epsilon)
        self.server_lr = float(server_lr)
        self.current_global_sd: Optional[dict[str, torch.Tensor]] = None

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Cache global model w^t before dispatching local training."""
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
        """Normalize pseudo-gradients g_i = w^t - w_i^* and solve epsilon-simplex QP."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        if self.current_global_sd is None:
            self.current_global_sd = {
                k: v.detach().cpu().clone()
                for k, v in valid_replies[0].content["arrays"].to_torch_state_dict().items()
            }

        global_flat = flatten_state_dict(self.current_global_sd)
        norm_grads: list[torch.Tensor] = []
        active_indices: list[int] = []

        for idx, msg in enumerate(valid_replies):
            local_flat = flatten_state_dict(msg.content["arrays"].to_torch_state_dict())
            g_i = global_flat - local_flat
            g_norm = float(torch.norm(g_i, p=2).item())
            if g_norm >= 1e-12:
                norm_grads.append(g_i / g_norm)
                active_indices.append(idx)

        total_examples = sum(
            int(msg.content["metrics"][self.weighted_by_key]) for msg in valid_replies
        )
        avg_loss = sum(
            float(msg.content["metrics"]["train_loss"])
            * float(msg.content["metrics"][self.weighted_by_key])
            for msg in valid_replies
        ) / max(1, total_examples)

        if not norm_grads:
            return (
                ArrayRecord(self.current_global_sd),
                MetricRecord({"train_loss": float(avg_loss)}),
            )

        m = len(norm_grads)
        g_mat = torch.stack(norm_grads, dim=0)
        lam0 = np.full(m, 1.0 / float(m), dtype=np.float64)

        if m == 1 or self.epsilon <= 1e-12:
            lam_star = lam0
        else:
            gram = (g_mat @ g_mat.T).double().cpu().numpy()
            bounds = [
                (
                    max(0.0, float(l0) - self.epsilon),
                    min(1.0, float(l0) + self.epsilon),
                )
                for l0 in lam0
            ]
            constraint = {
                "type": "eq",
                "fun": lambda l: float(np.sum(l) - 1.0),
                "jac": lambda l: np.ones_like(l),
            }
            res = minimize(
                fun=lambda l: float(l @ gram @ l),
                x0=lam0,
                jac=lambda l: 2.0 * (gram @ l),
                bounds=bounds,
                constraints=constraint,
                method="SLSQP",
                options={"ftol": 1e-10, "maxiter": 200},
            )
            if res.success and np.all(np.isfinite(res.x)):
                lam_star = np.clip(res.x, 0.0, None)
                s = float(np.sum(lam_star))
                lam_star = lam_star / s if s > 0.0 else lam0
            else:
                lam_star = lam0

        lam_t = torch.tensor(lam_star, dtype=torch.float32)
        d_flat = torch.sum(lam_t.unsqueeze(1) * g_mat, dim=0)
        new_sd = apply_flat_update(
            self.current_global_sd, d_flat, step_scale=-self.server_lr
        )
        self.current_global_sd = {k: v.clone() for k, v in new_sd.items()}
        return ArrayRecord(new_sd), MetricRecord({"train_loss": float(avg_loss)})
