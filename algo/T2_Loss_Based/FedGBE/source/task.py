"""Model, dataset partitioning, and generalization bound estimation for FedGBE.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedGBE.pdf
"""

import math
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.data import load_cifar10_centralized, load_cifar10_partition
from common.models import SimpleCNN as Net
from common.training import get_device, test_model, train_ce

__all__ = [
    "Net",
    "compute_bound_disagreement",
    "evaluate_per_sample_jsd_losses",
    "get_device",
    "load_centralized_dataset",
    "load_data",
    "test",
    "train",
]


def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    alpha: float = 0.5,
    seed: int = 42,
):
    """Load local train/test loaders and train labels for ``partition_id``."""
    return load_cifar10_partition(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha,
        seed=seed,
    )


def load_centralized_dataset(batch_size: int = 128):
    """Load centralized CIFAR-10 test set."""
    return load_cifar10_centralized(batch_size=batch_size)


def train(model, trainloader, epochs: int, lr: float, device):
    """Run standard local SGD cross-entropy training."""
    return train_ce(model=model, trainloader=trainloader, epochs=epochs, lr=lr, device=device)


def test(model, testloader, device):
    """Run evaluation returning ``(loss, accuracy)``."""
    return test_model(model=model, testloader=testloader, device=device)


def evaluate_per_sample_jsd_losses(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Compute bounded per-sample symmetric JSD losses in ``[0, 1]`` (Sec. 5.1.1)."""
    model.to(device)
    was_training = model.training
    model.eval()
    losses: list[np.ndarray] = []
    log2 = math.log(2.0)

    with torch.no_grad():
        for batch in dataloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = F.softmax(outputs, dim=-1).clamp(min=1e-12, max=1.0)
            one_hot = F.one_hot(labels, num_classes=probs.size(-1)).float()
            mix = (0.5 * (probs + one_hot)).clamp(min=1e-12)

            kl_p_m = torch.sum(probs * (torch.log(probs) - torch.log(mix)), dim=-1)
            true_mix = mix.gather(dim=1, index=labels.unsqueeze(1)).squeeze(1)
            kl_y_m = -torch.log(true_mix)
            jsd = torch.clamp(0.5 * (kl_p_m + kl_y_m) / log2, min=0.0, max=1.0)
            losses.append(jsd.cpu().numpy())

    if was_training:
        model.train()
    if not losses:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(losses).astype(np.float64)


def compute_bound_disagreement(
    per_sample_losses: Iterable[float],
    hellinger_eps: float = 0.2,
    num_delta_points: int = 10,
    bound_m: float = 1.0,
) -> tuple[float, float]:
    """Compute total generalization bound disagreement eta_j (Eqs. 8-11, 16-19).

    Returns ``(eta_j, var_l2)`` where ``var_l2 = V_P[L^2]``.
    """
    arr = np.asarray(list(per_sample_losses), dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0

    l2 = np.clip(arr * arr, 0.0, bound_m * bound_m)
    mu2 = float(np.mean(l2))
    var2 = float(np.var(l2, ddof=1)) if arr.size > 1 else 0.0
    if var2 <= 1e-12:
        return 0.0, 0.0

    m2 = float(bound_m) ** 2
    std2 = math.sqrt(var2)
    n_pts = max(1, int(num_delta_points))
    deltas = np.linspace(0.0, float(hellinger_eps), n_pts + 1)[1:]

    # Radius feasibility conditions from Theorems 3.1 (Eq. 9) & 3.2 (Eq. 11).
    rho2_u_max = (
        1.0 - (1.0 + ((m2 - mu2) / std2) ** 2) ** -0.5
        if (m2 - mu2) > 1e-12
        else 0.0
    )
    rho2_l_max = (
        1.0 - (1.0 + (mu2 / std2) ** 2) ** -0.5
        if mu2 > 1e-12
        else 0.0
    )

    eta = 0.0
    for delta in deltas:
        d2 = float(delta) ** 2

        if (m2 - mu2) > 1e-12 and rho2_u_max > 0.0:
            rho2_u = min(d2, rho2_u_max)
            lam_u = math.sqrt(max(0.0, rho2_u * (2.0 - rho2_u) * (1.0 - rho2_u) ** 2))
            delta_u = rho2_u * (2.0 - rho2_u) * ((m2 - mu2) - var2 / (m2 - mu2))
            upper = mu2 + 2.0 * lam_u * std2 + delta_u
        else:
            upper = mu2

        if mu2 > 1e-12 and rho2_l_max > 0.0:
            rho2_l = min(d2, rho2_l_max)
            lam_l = math.sqrt(max(0.0, rho2_l * (2.0 - rho2_l) * (1.0 - rho2_l) ** 2))
            delta_l = rho2_l * (2.0 - rho2_l) * (mu2 - var2 / mu2)
            lower = mu2 - 2.0 * lam_l * std2 - delta_l
        else:
            lower = mu2

        eta += abs(upper - lower)

    return float(eta), float(var2)
