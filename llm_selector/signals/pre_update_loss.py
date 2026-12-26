"""Branch 1E (Signal #16): Pre-SGD model-aware shock signal (`pre_update_loss`) on broadcast `w_{t-1}`."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_pre_update_loss_signal(
    model: torch.nn.Module,
    imgs: torch.Tensor | np.ndarray,
    lbls: np.ndarray | torch.Tensor,
    device: torch.device,
    num_classes: int = 10,
    batch_size: int = 256,
    norm_mean: tuple[float, ...] = (0.5, 0.5, 0.5),
    norm_std: tuple[float, ...] = (0.5, 0.5, 0.5),
    cap: float = 2.0,
) -> float:
    """Compute bounded pre-SGD normalized CE loss `min(CE(w_{t-1}) / ln(C), cap)` via 1 forward pass."""
    imgs_t = imgs if isinstance(imgs, torch.Tensor) else torch.as_tensor(imgs, dtype=torch.float32)
    lbls_t = lbls if isinstance(lbls, torch.Tensor) else torch.as_tensor(lbls, dtype=torch.long)
    n = int(lbls_t.numel())
    if n == 0:
        return 1.0

    ln_c = math.log(float(num_classes)) if num_classes > 1 else 1.0
    was_training = model.training
    model.to(device)
    model.eval()

    c_ch = int(imgs_t.shape[1]) if imgs_t.ndim == 4 else 3
    if len(norm_mean) == c_ch:
        mean_t = torch.tensor(norm_mean, dtype=torch.float32, device=device).view(1, c_ch, 1, 1)
        std_t = torch.tensor(norm_std, dtype=torch.float32, device=device).view(1, c_ch, 1, 1)
    else:
        mean_t = torch.full((1, c_ch, 1, 1), 0.5, dtype=torch.float32, device=device)
        std_t = torch.full((1, c_ch, 1, 1), 0.5, dtype=torch.float32, device=device)

    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, n, max(1, int(batch_size))):
            xb = imgs_t[start : start + batch_size].to(device=device, dtype=torch.float32)
            yb = lbls_t[start : start + batch_size].to(device=device, dtype=torch.long)
            if xb.max().item() <= 1.0 + 1e-4 and xb.min().item() >= -1e-4:
                xb = (xb - mean_t) / std_t
            outputs = model(xb)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            total_loss += float(F.cross_entropy(outputs, yb, reduction="sum").item())

    if was_training:
        model.train()

    avg_ce = total_loss / float(n)
    return float(min(max(avg_ce / ln_c, 0.0), float(cap)))
