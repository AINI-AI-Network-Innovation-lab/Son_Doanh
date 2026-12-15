"""High-throughput GPU training, evaluation, JSD, and gradient ops with zero per-batch CPU sync."""

from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _amp_ctx(device: torch.device, enabled: bool = True):
    if enabled and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def fast_train_ce(
    model: nn.Module,
    trainloader,
    epochs: int,
    lr: float,
    device: torch.device,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    use_amp: bool = True,
) -> float:
    """Train `model` with zero per-batch `.item()` CUDA synchronization stalls."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    model.to(device)
    model.train()

    running_loss = torch.zeros((), dtype=torch.float32, device=device)
    steps = 0
    ctx = _amp_ctx(device, enabled=use_amp)

    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"]
            labels = batch["label"]
            if images.device != device:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with ctx:
                outputs = model(images)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach().float()
            steps += 1

    if steps == 0:
        return 0.0
    return float((running_loss / float(steps)).item())


def fast_eval_accuracy(
    model: nn.Module,
    valloader,
    device: torch.device,
    use_amp: bool = True,
) -> float:
    """Compute accuracy on `valloader` with a single device-to-host sync at the end."""
    model.to(device)
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=device)
    total = 0
    ctx = _amp_ctx(device, enabled=use_amp)

    with torch.no_grad():
        for batch in valloader:
            images = batch["img"]
            labels = batch["label"]
            if images.device != device:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
            with ctx:
                outputs = model(images)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
            correct += (outputs.argmax(dim=1) == labels).sum()
            total += int(labels.size(0))

    if total == 0:
        return 0.0
    return float(correct.item()) / float(total)


def fast_full_batch_grad_norm_sq(
    model: nn.Module,
    loader,
    device: torch.device,
) -> float:
    """Compute exact full-batch pre-SGD squared gradient norm with single GPU sync."""
    criterion = nn.CrossEntropyLoss(reduction="sum")
    model.to(device)
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    total_samples = 0
    for batch in loader:
        images = batch["img"]
        labels = batch["label"]
        if images.device != device:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, labels)
        loss.backward()
        total_samples += int(labels.size(0))

    if total_samples <= 0:
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
        return 0.0

    inv_n = 1.0 / float(total_samples)
    sq_norm_t = torch.zeros((), dtype=torch.float32, device=device)
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float() * inv_n
            sq_norm_t += torch.sum(g * g)
    sq_norm = float(sq_norm_t.item())
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    return sq_norm


def fast_jsd_bound_disagreement(
    model: nn.Module,
    loader,
    device: torch.device,
    hellinger_eps: float = 0.2,
    num_delta_points: int = 10,
    bound_m: float = 1.0,
) -> float:
    """Compute FedGBE Hellinger bound disagreement accumulating JSD on GPU first."""
    model.to(device)
    was_training = model.training
    model.eval()
    jsd_chunks: list[torch.Tensor] = []
    log2 = math.log(2.0)

    with torch.no_grad():
        for batch in loader:
            images = batch["img"]
            labels = batch["label"]
            if images.device != device:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = F.softmax(outputs.float(), dim=-1).clamp(min=1e-12, max=1.0)
            one_hot = F.one_hot(labels, num_classes=probs.size(-1)).float()
            mix = (0.5 * (probs + one_hot)).clamp(min=1e-12)

            kl_p_m = torch.sum(probs * (torch.log(probs) - torch.log(mix)), dim=-1)
            true_mix = mix.gather(dim=1, index=labels.unsqueeze(1)).squeeze(1)
            kl_y_m = -torch.log(true_mix)
            jsd = torch.clamp(0.5 * (kl_p_m + kl_y_m) / log2, min=0.0, max=1.0)
            jsd_chunks.append(jsd)

    if was_training:
        model.train()
    if not jsd_chunks:
        return 0.0

    arr = torch.cat(jsd_chunks, dim=0).cpu().numpy().astype(np.float64)
    l2 = np.clip(arr * arr, 0.0, bound_m * bound_m)
    mu2 = float(np.mean(l2))
    var2 = float(np.var(l2, ddof=1)) if arr.size > 1 else 0.0
    if var2 <= 1e-12:
        return 0.0

    m2 = float(bound_m) ** 2
    std2 = math.sqrt(var2)
    deltas = np.linspace(0.0, float(hellinger_eps), max(1, int(num_delta_points)) + 1)[1:]
    rho2_u_max = (
        1.0 - (1.0 + ((m2 - mu2) / std2) ** 2) ** -0.5 if (m2 - mu2) > 1e-12 else 0.0
    )
    rho2_l_max = 1.0 - (1.0 + (mu2 / std2) ** 2) ** -0.5 if mu2 > 1e-12 else 0.0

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

    return float(eta)
