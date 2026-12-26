"""Branch 1D: Local k-NN label disagreement (`r_knn_disagree`) on standardized 20-D descriptors."""

from __future__ import annotations

import numpy as np
import torch


def compute_knn_disagreement(
    raw20: torch.Tensor,
    lbls_np: np.ndarray,
    exec_device: torch.device,
    *,
    knn_k: int = 5,
    max_knn_samples: int = 1000,
) -> float:
    """Compute fraction of k-nearest neighbors in standardized 20-D feature space with differing labels."""
    n_k = int(raw20.shape[0])
    if n_k <= 1:
        return 0.0

    if n_k > int(max_knn_samples):
        sub_np = np.linspace(0, n_k - 1, num=int(max_knn_samples), dtype=np.int64)
        sub_idx = torch.as_tensor(sub_np, dtype=torch.long, device=exec_device)
        raw_sub = raw20.index_select(0, sub_idx)
        y_sub = torch.as_tensor(lbls_np[sub_np], dtype=torch.long, device=exec_device)
    else:
        raw_sub = raw20
        y_sub = torch.as_tensor(lbls_np, dtype=torch.long, device=exec_device)

    n_s = int(raw_sub.shape[0])
    z_sub = (raw_sub - raw_sub.mean(dim=0, keepdim=True)) / (
        raw_sub.std(dim=0, unbiased=False, keepdim=True) + 1e-6
    )
    z_norm = z_sub / (torch.norm(z_sub, dim=1, keepdim=True) + 1e-8)
    sim = z_norm @ z_norm.T

    # Deterministic index tie-breaker guarantees CPU/CUDA topk parity on duplicated samples
    tie_break = (
        torch.arange(n_s, dtype=torch.float64, device=exec_device).unsqueeze(0) * 1e-12
    )
    sim = sim - tie_break
    sim.fill_diagonal_(-10.0)
    k_eff = min(int(knn_k), n_s - 1)
    nn_idx = torch.topk(sim, k=k_eff, dim=1, largest=True, sorted=True).indices
    return float((y_sub[nn_idx] != y_sub.unsqueeze(1)).to(torch.float64).mean().item())
