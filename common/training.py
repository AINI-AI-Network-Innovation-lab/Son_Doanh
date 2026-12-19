"""Shared PyTorch training, evaluation, and state-dict tensor helpers."""

from typing import Mapping, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def get_device() -> torch.device:
    """Return the active CUDA device if available, otherwise CPU."""
    return torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")


def train_ce(
    model: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
    max_steps: int | None = None,
) -> float:
    """Train ``model`` with CrossEntropyLoss + SGD and return average batch loss."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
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


def compute_full_batch_grad_norm_sq(
    model: nn.Module, trainloader: DataLoader, device: torch.device
) -> float:
    """Compute squared L2 norm of the exact full-batch gradient over ``trainloader``."""
    criterion = nn.CrossEntropyLoss(reduction="sum")
    model.to(device)
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    total_samples = 0
    for batch in trainloader:
        images = batch["img"].to(device)
        labels = batch["label"].to(device)
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, labels)
        loss.backward()
        total_samples += int(labels.size(0))

    sq_norm = 0.0
    if total_samples > 0:
        inv_n = 1.0 / float(total_samples)
        for p in model.parameters():
            if p.grad is not None:
                g = p.grad.detach().float() * inv_n
                sq_norm += float(torch.sum(g * g).item())
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    return sq_norm


def find_last_linear_weight_key(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Return key of the final 2D classification layer weight tensor."""
    weight_2d_keys = [
        k for k, v in state_dict.items() if k.endswith(".weight") and v.ndim == 2
    ]
    if not weight_2d_keys:
        raise ValueError("No 2D linear layer weight found in state_dict")
    return weight_2d_keys[-1]


def _is_trainable_float_key(key: str, tensor: torch.Tensor) -> bool:
    """Return True for floating parameters/weights excluding BatchNorm running statistics."""
    return tensor.is_floating_point() and not (
        key.endswith(".running_mean")
        or key.endswith(".running_var")
        or key.endswith(".num_batches_tracked")
    )


def flatten_state_dict(
    state_dict: Mapping[str, torch.Tensor], include_bn_stats: bool = False
) -> torch.Tensor:
    """Flatten floating-point tensors in ``state_dict`` into a 1D float32 CPU vector."""
    parts = [
        v.detach().float().cpu().reshape(-1)
        for k, v in state_dict.items()
        if (v.is_floating_point() if include_bn_stats else _is_trainable_float_key(k, v))
    ]
    return torch.cat(parts) if parts else torch.empty(0, dtype=torch.float32)


def state_dict_l1_distance(
    a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]
) -> float:
    """Compute L1 distance between floating-point tensors of two state dicts."""
    l1_sum = 0.0
    for k, va in a.items():
        if va.is_floating_point() and not k.endswith(".num_batches_tracked") and k in b:
            diff = va.detach().float().cpu() - b[k].detach().float().cpu()
            l1_sum += float(torch.sum(torch.abs(diff)).item())
    return l1_sum


def state_dict_l2_distance(
    a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]
) -> float:
    """Compute Euclidean (L2) distance between floating-point tensors of two state dicts."""
    sq_sum = 0.0
    for k, va in a.items():
        if va.is_floating_point() and not k.endswith(".num_batches_tracked") and k in b:
            diff = va.detach().float().cpu() - b[k].detach().float().cpu()
            sq_sum += float(torch.sum(diff * diff).item())
    return float(sq_sum ** 0.5)


def apply_flat_update(
    base_state_dict: Mapping[str, torch.Tensor],
    flat_direction: torch.Tensor,
    step_scale: float = -1.0,
    fallback_state_dicts: Sequence[Mapping[str, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    """Apply ``base + step_scale * unflatten(flat_direction)`` to trainable weights.

    BatchNorm ``running_mean`` / ``running_var`` buffers are averaged across
    ``fallback_state_dicts`` when supplied instead of receiving pseudo-gradient steps.
    """
    updated: dict[str, torch.Tensor] = {}
    offset = 0
    direction_cpu = flat_direction.detach().float().cpu()
    for key, ref_tensor in base_state_dict.items():
        if not ref_tensor.is_floating_point() or key.endswith(".num_batches_tracked"):
            target_dtype = torch.int64 if key.endswith(".num_batches_tracked") else ref_tensor.dtype
            updated[key] = ref_tensor.detach().cpu().to(target_dtype).clone()
            continue
        if not _is_trainable_float_key(key, ref_tensor):
            if fallback_state_dicts:
                acc = torch.zeros_like(ref_tensor, dtype=torch.float32, device="cpu")
                inv_k = 1.0 / float(len(fallback_state_dicts))
                for sd in fallback_state_dicts:
                    acc += inv_k * sd[key].detach().float().cpu()
                updated[key] = acc.to(ref_tensor.dtype)
            else:
                updated[key] = ref_tensor.detach().cpu().clone()
            continue
        numel = ref_tensor.numel()
        delta = direction_cpu[offset : offset + numel].reshape(ref_tensor.shape)
        val = ref_tensor.detach().float().cpu() + float(step_scale) * delta
        updated[key] = val.to(ref_tensor.dtype)
        offset += numel
    return updated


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
        if not ref_tensor.is_floating_point() or key.endswith(".num_batches_tracked"):
            target_dtype = torch.int64 if key.endswith(".num_batches_tracked") else ref_tensor.dtype
            aggregated[key] = ref_tensor.detach().cpu().to(target_dtype).clone()
            continue
        acc = torch.zeros_like(ref_tensor, dtype=torch.float32, device="cpu")
        for w, sd in zip(norm_weights, state_dicts):
            acc += w * sd[key].detach().float().cpu()
        aggregated[key] = acc.to(ref_tensor.dtype)
    return aggregated
