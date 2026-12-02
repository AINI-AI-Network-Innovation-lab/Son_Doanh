"""Shared PyTorch training, evaluation, and state-dict tensor helpers."""

from typing import Mapping, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def get_device() -> torch.device:
    """Return CUDA device 0 if available, otherwise CPU."""
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def train_ce(
    model: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    momentum: float = 0.9,
    max_steps: int | None = None,
) -> float:
    """Train ``model`` with CrossEntropyLoss + SGD and return average batch loss."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model.to(device)
    model.train()

    running_loss = 0.0
    steps = 0
    for _ in range(epochs):
        for batch in trainloader:
            if max_steps is not None and steps >= max_steps:
                break
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1
        if max_steps is not None and steps >= max_steps:
            break

    return running_loss / max(1, steps)


def test_model(
    model: nn.Module, testloader: DataLoader, device: torch.device
) -> tuple[float, float]:
    """Evaluate ``model`` on ``testloader`` and return ``(avg_loss, accuracy)``."""
    criterion = nn.CrossEntropyLoss()
    model.to(device)
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            total_loss += float(criterion(outputs, labels).item()) * labels.size(0)
            correct += int((outputs.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def flatten_state_dict(state_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Flatten floating-point tensors in ``state_dict`` into a 1D float32 CPU vector."""
    parts = [v.detach().float().cpu().reshape(-1) for v in state_dict.values() if v.is_floating_point()]
    return torch.cat(parts) if parts else torch.empty(0, dtype=torch.float32)


def state_dict_l2_distance(
    a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]
) -> float:
    """Compute Euclidean (L2) distance between floating-point tensors of two state dicts."""
    sq_sum = 0.0
    for k, va in a.items():
        if va.is_floating_point() and k in b:
            diff = va.detach().float().cpu() - b[k].detach().float().cpu()
            sq_sum += float(torch.sum(diff * diff).item())
    return float(sq_sum ** 0.5)


def weighted_state_dict_average(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
) -> dict[str, torch.Tensor]:
    """Compute weighted average of PyTorch state dicts, preserving integer buffer dtypes."""
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    total_w = float(sum(weights))
    if total_w <= 0.0:
        norm_weights = [1.0 / len(state_dicts)] * len(state_dicts)
    else:
        norm_weights = [float(w) / total_w for w in weights]

    aggregated: dict[str, torch.Tensor] = {}
    for key, ref_tensor in state_dicts[0].items():
        if not ref_tensor.is_floating_point():
            aggregated[key] = ref_tensor.detach().cpu().clone()
            continue
        acc = torch.zeros_like(ref_tensor, dtype=torch.float32, device="cpu")
        for w, sd in zip(norm_weights, state_dicts):
            acc += w * sd[key].detach().float().cpu()
        aggregated[key] = acc.to(ref_tensor.dtype)
    return aggregated
