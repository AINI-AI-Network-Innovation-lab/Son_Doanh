"""High-throughput GPU training, evaluation, JSD, and gradient ops with zero per-batch CPU sync."""

from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_amp_dtype(device: torch.device, enabled: bool = True) -> tuple[torch.dtype | None, bool]:
    """Select hardware Tensor Core dtype: `bfloat16` on Ampere+ (sm_80+), `float16`+GradScaler on Turing/Volta (T4/V100)."""
    if not enabled or device.type != "cuda":
        return None, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16, False
    if major == 7:
        return torch.float16, True
    return None, False


def _amp_ctx(device: torch.device, enabled: bool = True):
    amp_dtype, _ = _resolve_amp_dtype(device, enabled=enabled)
    if amp_dtype is not None:
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return nullcontext()


def _iter_batches(
    data,
    labels: torch.Tensor | None = None,
    batch_size: int = 64,
    shuffle: bool = False,
):
    """Yield `(images, labels)` batches from either a DataLoader or `(images, labels)` tensors."""
    if labels is None:
        for batch in data:
            yield batch["img"], batch["label"]
        return

    n = int(labels.size(0))
    if n == 0:
        return
    bs = max(1, int(batch_size))
    if shuffle:
        perm = torch.randperm(n, device=data.device)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            yield data[idx], labels[idx]
    else:
        for start in range(0, n, bs):
            end = min(start + bs, n)
            yield data[start:end], labels[start:end]


def fast_train_ce(
    model: nn.Module,
    trainloader,
    labels: torch.Tensor | None = None,
    *,
    epochs: int = 1,
    lr: float = 0.01,
    device: torch.device,
    batch_size: int = 64,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    use_amp: bool = True,
) -> float:
    """Train `model` with multi-tensor `foreach` SGD, Ampere bf16 / T4 fp16 AMP, and zero per-batch `.item()` stalls.

    Accepts either `(model, dataloader, epochs=..., lr=..., device=...)` or
    `(model, images_tensor, labels_tensor, epochs=..., batch_size=..., lr=..., device=...)`.
    """
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device != device:
        model.to(device)
    use_foreach = device.type == "cuda"
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        foreach=use_foreach,
    )
    model.train()

    running_loss = torch.zeros((), dtype=torch.float32, device=device)
    steps = 0
    amp_dtype, need_scaler = _resolve_amp_dtype(device, enabled=use_amp)
    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    scaler = torch.amp.GradScaler("cuda") if need_scaler else None

    for _ in range(int(epochs)):
        for images, batch_labels in _iter_batches(
            trainloader, labels=labels, batch_size=batch_size, shuffle=(labels is not None)
        ):
            if images.device != device:
                images = images.to(device, non_blocking=True)
                batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with ctx:
                outputs = model(images)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                loss = F.cross_entropy(outputs, batch_labels)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running_loss += loss.detach().float()
            steps += 1

    if steps == 0:
        return 0.0
    return float((running_loss / float(steps)).item())


def fast_eval_acc_and_loss(
    model: nn.Module,
    valloader,
    labels: torch.Tensor | None = None,
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp: bool = True,
) -> tuple[float, float]:
    """Compute `(accuracy, mean_ce_loss)` in a single GPU pass with one host sync."""
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device != device:
        model.to(device)
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=device)
    loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    total = 0
    ctx = _amp_ctx(device, enabled=use_amp)

    with torch.no_grad():
        for images, batch_labels in _iter_batches(valloader, labels=labels, batch_size=batch_size, shuffle=False):
            if images.device != device:
                images = images.to(device, non_blocking=True)
                batch_labels = batch_labels.to(device, non_blocking=True)
            with ctx:
                outputs = model(images)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                batch_loss = F.cross_entropy(outputs.float(), batch_labels, reduction="sum")
            correct += (outputs.argmax(dim=1) == batch_labels).sum()
            loss_sum += batch_loss.detach().float()
            total += int(batch_labels.size(0))

    if total == 0:
        return 0.0, 0.0
    return float(correct.item()) / float(total), float(loss_sum.item()) / float(total)


def fast_eval_accuracy(
    model: nn.Module,
    valloader,
    labels: torch.Tensor | None = None,
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp: bool = True,
) -> float:
    """Compute accuracy on a DataLoader or `(images, labels)` tensors."""
    acc, _ = fast_eval_acc_and_loss(
        model,
        valloader,
        labels=labels,
        device=device,
        batch_size=batch_size,
        use_amp=use_amp,
    )
    return acc


def fast_eval_packed_clients(
    model: nn.Module,
    packed_images: torch.Tensor,
    packed_labels: torch.Tensor,
    client_slices: list[tuple[int, int]],
    device: torch.device,
    batch_size: int = 2048,
    use_amp: bool = True,
) -> tuple[list[float], float]:
    """Evaluate `model` across all clients in one large-batch forward pass and one GPU sync."""
    n_total = int(packed_labels.size(0))
    if n_total == 0:
        zeros = [0.0 for _ in client_slices]
        return zeros, 0.0

    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device != device:
        model.to(device)
    model.eval()
    ctx = _amp_ctx(device, enabled=use_amp)
    matches = torch.empty(n_total, dtype=torch.bool, device=device)

    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            imgs = packed_images[start:end]
            lbls = packed_labels[start:end]
            if imgs.device != device:
                imgs = imgs.to(device, non_blocking=True)
                lbls = lbls.to(device, non_blocking=True)
            with ctx:
                outputs = model(imgs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
            matches[start:end] = outputs.argmax(dim=1) == lbls

    num_clients = len(client_slices)
    correct_vec = torch.zeros(num_clients, dtype=torch.int64, device=device)
    for cid, (s, e) in enumerate(client_slices):
        if e > s:
            correct_vec[cid] = matches[s:e].sum()

    correct_cpu = correct_vec.cpu().tolist()
    accs: list[float] = []
    for cid, (s, e) in enumerate(client_slices):
        cnt = e - s
        accs.append(round(float(correct_cpu[cid]) / float(cnt), 6) if cnt > 0 else 0.0)
    mean_acc = float(np.mean(accs)) if accs else 0.0
    return accs, round(mean_acc, 6)


def fast_full_batch_grad_norm_sq(
    model: nn.Module,
    loader,
    labels: torch.Tensor | None = None,
    *,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """Compute exact full-batch pre-SGD squared gradient norm with single GPU sync."""
    criterion = nn.CrossEntropyLoss(reduction="sum")
    model.to(device)
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    total_samples = 0
    for images, batch_labels in _iter_batches(loader, labels=labels, batch_size=batch_size, shuffle=False):
        if images.device != device:
            images = images.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, batch_labels)
        loss.backward()
        total_samples += int(batch_labels.size(0))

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
    labels: torch.Tensor | None = None,
    *,
    device: torch.device,
    batch_size: int = 256,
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
        for images, batch_labels in _iter_batches(loader, labels=labels, batch_size=batch_size, shuffle=False):
            if images.device != device:
                images = images.to(device, non_blocking=True)
                batch_labels = batch_labels.to(device, non_blocking=True)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = F.softmax(outputs.float(), dim=-1).clamp(min=1e-12, max=1.0)
            one_hot = F.one_hot(batch_labels, num_classes=probs.size(-1)).float()
            mix = (0.5 * (probs + one_hot)).clamp(min=1e-12)

            kl_p_m = torch.sum(probs * (torch.log(probs) - torch.log(mix)), dim=-1)
            true_mix = mix.gather(dim=1, index=batch_labels.unsqueeze(1)).squeeze(1)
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
