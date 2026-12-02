"""Flower Server strategy for FedAWARE.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedAWARE.pdf (Sec. 3, Alg. 1, App. B.1)
"""

from typing import Iterable, Optional

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy_base import WeightedFedAvg
from common.training import apply_flat_update, flatten_state_dict


def _solve_frank_wolfe_min_norm(
    gram: np.ndarray, max_iters: int = 20, tol: float = 1e-12
) -> np.ndarray:
    """Solve argmin_{lambda in Delta} lambda^T G lambda via Frank-Wolfe."""
    n = gram.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    lam = np.full(n, 1.0 / float(n), dtype=np.float64)
    for _ in range(max_iters):
        grad = gram @ lam
        t_idx = int(np.argmin(grad))
        e_t = np.zeros(n, dtype=np.float64)
        e_t[t_idx] = 1.0
        diff = e_t - lam
        denom = float(diff @ gram @ diff)
        if denom <= 1e-16:
            break
        numer = float(-(grad @ diff))
        gamma = float(np.clip(numer / denom, 0.0, 1.0))
        lam = (1.0 - gamma) * lam + gamma * e_t
        if gamma <= tol:
            break

    lam = np.clip(lam, 0.0, None)
    s = float(np.sum(lam))
    return lam / s if s > 0.0 else np.full(n, 1.0 / float(n), dtype=np.float64)


class FedAWARE(WeightedFedAvg):
    """Federated Adaptive Weighted AggREgator with momentum buffers and Frank-Wolfe QP."""

    def __init__(
        self,
        momentum_alpha: float = 0.5,
        server_lr: float = 1.0,
        frank_wolfe_iters: int = 20,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.momentum_alpha = float(momentum_alpha)
        self.server_lr = float(server_lr)
        self.frank_wolfe_iters = int(frank_wolfe_iters)
        self.current_global_sd: Optional[dict[str, torch.Tensor]] = None
        self.client_momentum: dict[int, torch.Tensor] = {}

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Cache current global model x^t before dispatching training rounds."""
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
        """Update client momentum vectors m_i^t on CPU and solve min-norm point via Frank-Wolfe."""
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
        alpha = self.momentum_alpha

        for msg in valid_replies:
            cid = int(msg.metadata.src_node_id)
            local_sd = msg.content["arrays"].to_torch_state_dict()
            local_flat = flatten_state_dict(local_sd)
            pseudo_grad = global_flat - local_flat
            if cid not in self.client_momentum:
                self.client_momentum[cid] = alpha * pseudo_grad
            else:
                self.client_momentum[cid] = (
                    (1.0 - alpha) * self.client_momentum[cid] + alpha * pseudo_grad
                )

        # Restrict simplex optimization to clients observed at least once (non-zero state).
        seen_cids = list(self.client_momentum.keys())
        m_mat = torch.stack([self.client_momentum[cid] for cid in seen_cids], dim=0)
        gram = (m_mat @ m_mat.T).double().cpu().numpy()
        lam = _solve_frank_wolfe_min_norm(gram, max_iters=self.frank_wolfe_iters)

        lam_t = torch.tensor(lam, dtype=torch.float32)
        d_flat = torch.sum(lam_t.unsqueeze(1) * m_mat, dim=0)

        new_sd = apply_flat_update(
            self.current_global_sd, d_flat, step_scale=-self.server_lr
        )
        self.current_global_sd = {k: v.clone() for k, v in new_sd.items()}

        total_examples = sum(
            int(msg.content["metrics"][self.weighted_by_key]) for msg in valid_replies
        )
        avg_loss = sum(
            float(msg.content["metrics"]["train_loss"])
            * float(msg.content["metrics"][self.weighted_by_key])
            for msg in valid_replies
        ) / max(1, total_examples)
        return ArrayRecord(new_sd), MetricRecord({"train_loss": float(avg_loss)})
