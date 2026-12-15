"""Fast tensor loaders and Round-1 signal matrix Y = [Y1..Y12] extractor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from common.data import compute_label_counts, compute_label_distribution, compute_shannon_entropy
from common.dynamic_data import (
    CIFAR10_STATS_NORM,
    CIFAR10_STD_NORM,
    PARTITION_REGISTRY,
    TRANSFORM_REGISTRY,
    ClientRawSplit,
    load_base_cifar10_train,
    validate_partition_output,
    validate_transform_output,
)
from common.training import (
    find_last_linear_weight_key,
    flatten_state_dict,
    state_dict_l1_distance,
    state_dict_l2_distance,
    weighted_state_dict_average,
)
from llm_selector.fast_ops import (
    fast_full_batch_grad_norm_sq,
    fast_jsd_bound_disagreement as compute_jsd_bound_disagreement,
    fast_train_ce,
)


class _LenProxy:
    def __init__(self, n: int) -> None:
        self._n = int(n)

    def __len__(self) -> int:
        return self._n


class FastTensorLoader:
    """Zero-collation batch iterator compatible with PyTorch DataLoader loops."""

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        batch_size: int,
        shuffle: bool = False,
        augment: bool = False,
        norm_mean: tuple[float, float, float] | None = None,
        norm_std: tuple[float, float, float] | None = None,
        seed: int = 42,
    ) -> None:
        self.images = images
        self.labels = labels
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.augment = bool(augment)
        self.dataset = _LenProxy(int(labels.size(0)))
        gen_dev = "cuda" if images.is_cuda else "cpu"
        self._gen = torch.Generator(device=gen_dev).manual_seed(int(seed))
        self._cpu_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
        if self.augment and norm_mean is not None and norm_std is not None:
            self._mean = torch.tensor(norm_mean, dtype=torch.float32, device=images.device).view(1, 3, 1, 1)
            self._std = torch.tensor(norm_std, dtype=torch.float32, device=images.device).view(1, 3, 1, 1)
        else:
            self._mean = None
            self._std = None

    def __len__(self) -> int:
        n = len(self.dataset)
        return (n + self.batch_size - 1) // self.batch_size if n > 0 else 0

    def __iter__(self):
        n = len(self.dataset)
        if n == 0:
            return
        perm = (
            torch.randperm(n, generator=self._gen, device=self.images.device)
            if self.shuffle
            else None
        )

        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            if perm is not None:
                idx = perm[start:end]
                imgs = self.images[idx]
                lbls = self.labels[idx]
            else:
                imgs = self.images[start:end]
                lbls = self.labels[start:end]

            if self.augment and self._mean is not None and self._std is not None:
                padded = F.pad(imgs, (4, 4, 4, 4), mode="constant", value=0.0)
                top = int(torch.randint(0, 9, (1,), generator=self._cpu_gen).item())
                left = int(torch.randint(0, 9, (1,), generator=self._cpu_gen).item())
                cropped = padded[:, :, top : top + 32, left : left + 32]
                if bool(torch.rand(1, generator=self._cpu_gen).item() < 0.5):
                    cropped = torch.flip(cropped, dims=[3])
                imgs = (cropped - self._mean) / self._std

            yield {"img": imgs, "label": lbls}


@dataclass
class ClientComboData:
    """Pre-built train/val loaders and static label metrics for one client k."""

    cid: int
    trainloader: FastTensorLoader
    eval_trainloader: FastTensorLoader
    valloader: FastTensorLoader
    num_train: int
    num_val: int
    discrepancy_l1: float
    label_entropy: float
    label_counts: list[int]
    label_share_score: float


def compute_jsd_bound_disagreement(
    model: torch.nn.Module,
    loader: FastTensorLoader,
    device: torch.device,
    hellinger_eps: float = 0.2,
    num_delta_points: int = 10,
    bound_m: float = 1.0,
) -> float:
    """Compute FedGBE Hellinger bound disagreement eta_j on `model` over `loader`."""
    model.to(device)
    was_training = model.training
    model.eval()
    losses: list[np.ndarray] = []
    log2 = math.log(2.0)

    with torch.no_grad():
        for batch in loader:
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
        return 0.0

    arr = np.concatenate(losses).astype(np.float64)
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


def build_combo_client_data(
    partition_name: str,
    transform_name: str,
    seed: int,
    num_partitions: int = 10,
    batch_size: int = 64,
    alpha: float = 0.3,
    test_size: float = 0.2,
    augment: bool = False,
    subsample_ratio: float = 1.0,
    num_classes: int = 10,
    device: torch.device | None = None,
) -> list[ClientComboData]:
    """Partition and transform CIFAR-10 for `(partition_name, transform_name, seed)` across `K` clients."""
    imgs_all, y_all, feats_all = load_base_cifar10_train()
    raw_parts = PARTITION_REGISTRY[partition_name](
        y_all, feats_all, num_partitions, int(seed), {"alpha": float(alpha)}
    )
    parts = validate_partition_output(
        raw_parts, num_partitions=num_partitions, n_total=len(y_all), name=partition_name
    )

    norm_mean, norm_std = CIFAR10_STATS_NORM if augment else CIFAR10_STD_NORM
    mean_t = torch.tensor(norm_mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(norm_std, dtype=torch.float32).view(1, 3, 1, 1)
    tf_fn = TRANSFORM_REGISTRY[transform_name]
    store_device = device if (device is not None and device.type == "cuda") else torch.device("cpu")

    raw_clients: list[dict[str, Any]] = []
    count_rows: list[np.ndarray] = []

    for cid in range(num_partitions):
        c_idx = parts[cid]
        rng_split = np.random.default_rng(int(seed) + cid * 17)
        perm_idx = rng_split.permutation(c_idx)
        if 0.0 < subsample_ratio < 1.0:
            keep = max(8, int(round(len(perm_idx) * subsample_ratio)))
            perm_idx = perm_idx[:keep]

        n_val = max(1, int(round(len(perm_idx) * test_size)))
        if len(perm_idx) - n_val < 2:
            n_val = max(0, len(perm_idx) - 2)
        val_idx = perm_idx[:n_val]
        tr_idx = perm_idx[n_val:]

        tr_raw = ClientRawSplit(
            images_0_1=imgs_all[tr_idx].clone(),
            labels=y_all[tr_idx].copy(),
            partition_id=cid,
            num_partitions=num_partitions,
            round_seed=int(seed),
        )
        val_raw = ClientRawSplit(
            images_0_1=imgs_all[val_idx].clone(),
            labels=y_all[val_idx].copy(),
            partition_id=cid,
            num_partitions=num_partitions,
            round_seed=int(seed),
        )
        tr_imgs, tr_lbls = validate_transform_output(
            *tf_fn(tr_raw.images_0_1, tr_raw.labels, cid, num_partitions, int(seed)),
            expected_shape=tuple(tr_raw.images_0_1.shape),
            name=transform_name,
        )
        val_imgs, val_lbls = validate_transform_output(
            *tf_fn(val_raw.images_0_1, val_raw.labels, cid, num_partitions, int(seed)),
            expected_shape=tuple(val_raw.images_0_1.shape),
            name=transform_name,
        )

        tr_norm = ((tr_imgs - mean_t) / std_t).to(store_device)
        val_norm = ((val_imgs - mean_t) / std_t).to(store_device)
        tr_train_tensor = tr_imgs.to(store_device) if augment else tr_norm
        tr_lbl_t = torch.as_tensor(tr_lbls, dtype=torch.long, device=store_device)
        val_lbl_t = torch.as_tensor(val_lbls, dtype=torch.long, device=store_device)

        counts = compute_label_counts(tr_lbls.tolist(), num_classes=num_classes)
        dist = compute_label_distribution(tr_lbls.tolist(), num_classes=num_classes)
        unif = np.full(num_classes, 1.0 / float(num_classes), dtype=np.float64)
        discrepancy = float(np.sum(np.abs(dist - unif))) if len(tr_lbls) > 0 else 0.0
        entropy = float(compute_shannon_entropy(dist, normalize=True))

        count_rows.append(counts.astype(np.float64))
        raw_clients.append(
            {
                "cid": cid,
                "tr_train_tensor": tr_train_tensor,
                "tr_norm": tr_norm,
                "tr_lbl_t": tr_lbl_t,
                "val_norm": val_norm,
                "val_lbl_t": val_lbl_t,
                "discrepancy": discrepancy,
                "entropy": entropy,
                "counts": [int(c) for c in counts],
            }
        )

    counts_mat = np.vstack(count_rows)
    totals = counts_mat.sum(axis=0)
    present = totals > 0.0
    if np.any(present):
        shares = (counts_mat[:, present] / totals[present]).sum(axis=1)
    else:
        shares = np.ones(num_partitions, dtype=np.float64)

    clients: list[ClientComboData] = []
    for item, share in zip(raw_clients, shares):
        cid = item["cid"]
        trainloader = FastTensorLoader(
            images=item["tr_train_tensor"],
            labels=item["tr_lbl_t"],
            batch_size=batch_size,
            shuffle=True,
            augment=augment,
            norm_mean=norm_mean,
            norm_std=norm_std,
            seed=int(seed) * 100 + cid,
        )
        eval_trainloader = FastTensorLoader(
            images=item["tr_norm"],
            labels=item["tr_lbl_t"],
            batch_size=1024,
            shuffle=False,
            augment=False,
        )
        valloader = FastTensorLoader(
            images=item["val_norm"],
            labels=item["val_lbl_t"],
            batch_size=1024,
            shuffle=False,
            augment=False,
        )
        clients.append(
            ClientComboData(
                cid=cid,
                trainloader=trainloader,
                eval_trainloader=eval_trainloader,
                valloader=valloader,
                num_train=len(trainloader.dataset),
                num_val=len(valloader.dataset),
                discrepancy_l1=float(item["discrepancy"]),
                label_entropy=float(item["entropy"]),
                label_counts=item["counts"],
                label_share_score=float(share),
            )
        )
    return clients


def run_round1_and_extract_signals(
    model_cls: type[torch.nn.Module],
    initial_sd: dict[str, torch.Tensor],
    clients: list[ClientComboData],
    local_epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int = 42,
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    """Run Round 1 once across all `K` clients and extract `Y = [Y1, ..., Y12]` (12 x K).

    Returns:
        `(Y_matrix, round1_client_records)` where `Y_matrix[m]` has length `K` for algorithm `m+1`.
    """
    k_clients = len(clients)
    y1_disco: list[float] = []
    y2_imp: list[float] = []
    y3_la: list[float] = []
    y4_gbe: list[float] = []
    y5_a2w: list[float] = []
    y6_aaw: list[float] = []

    local_sds: list[dict[str, torch.Tensor]] = []
    round1_records: list[dict[str, Any]] = []

    work_model = model_cls().to(device)

    for c in clients:
        y1_disco.append(c.discrepancy_l1)
        y2_imp.append(c.label_entropy)
        y3_la.append(c.label_share_score)

        work_model.load_state_dict(initial_sd)

        eta_k = compute_jsd_bound_disagreement(work_model, c.eval_trainloader, device)
        grad_sq_k = fast_full_batch_grad_norm_sq(work_model, c.eval_trainloader, device)
        y4_gbe.append(float(eta_k))
        y6_aaw.append(float(grad_sq_k))

        torch.manual_seed(int(seed) * 1000 + c.cid)
        loss_k = fast_train_ce(
            model=work_model,
            trainloader=c.trainloader,
            epochs=local_epochs,
            lr=lr,
            device=device,
            weight_decay=weight_decay,
        )
        y5_a2w.append(float(loss_k))

        sd_cpu = {k: v.detach().cpu().clone() for k, v in work_model.state_dict().items()}
        local_sds.append(sd_cpu)
        round1_records.append(
            {
                "cid": c.cid,
                "state_dict": sd_cpu,
                "metrics": {
                    "train_loss": float(loss_k),
                    "num-examples": int(c.num_train),
                    "discrepancy": float(c.discrepancy_l1),
                    "label_entropy": float(c.label_entropy),
                    "label_counts": list(c.label_counts),
                    "bound_disagreement": float(eta_k),
                    "grad_norm_sq": float(grad_sq_k),
                },
            }
        )

    # Post-SGD geometric signals Y7..Y12 across all K clients
    global_flat = flatten_state_dict(initial_sd)
    local_flats = torch.stack([flatten_state_dict(sd) for sd in local_sds], dim=0)
    pseudo_grads = global_flat.unsqueeze(0) - local_flats  # [K, P]
    taus = local_flats - global_flat.unsqueeze(0)  # [K, P]

    # Y7 (FedAWARE): L2 norm of pseudo-gradient ||w_0 - w_k||_2
    grad_norms = torch.norm(pseudo_grads, p=2, dim=1)
    y7_aware = [float(x) for x in grad_norms.tolist()]

    # Y8 (FedAWA): L2 distance ||tau_k - tau_g||_2
    counts_t = torch.tensor([float(c.num_train) for c in clients], dtype=torch.float32)
    lam0 = counts_t / counts_t.sum().clamp(min=1e-12)
    tau_g = torch.sum(lam0.unsqueeze(1) * taus, dim=0)
    tau_dists = torch.norm(taus - tau_g.unsqueeze(0), p=2, dim=1)
    y8_awa = [float(x) for x in tau_dists.tolist()]

    # Y9 (FedMGDA+): Cosine alignment of unit pseudo-gradient with mean unit direction
    unit_grads = pseudo_grads / grad_norms.unsqueeze(1).clamp(min=1e-12)
    mean_unit = unit_grads.mean(dim=0, keepdim=True)
    if float(torch.norm(mean_unit, p=2).item()) >= 1e-12:
        cos_align = F.cosine_similarity(unit_grads, mean_unit.expand_as(unit_grads), dim=1)
        y9_mgda = [float(x) for x in cos_align.tolist()]
    else:
        y9_mgda = [0.0] * k_clients

    # Y10 (RegSimAgg): L1 distance to unweighted cloud centroid p_hat
    p_hat = weighted_state_dict_average(local_sds, [1.0] * k_clients)
    y10_regsim = [float(state_dict_l1_distance(sd, p_hat)) for sd in local_sds]

    # Y11 (FedCW): L2 divergence on full state_dict from initial global model
    y11_fedcw = [float(state_dict_l2_distance(initial_sd, sd)) for sd in local_sds]

    # Y12 (ShapFed-WA): Last-layer class-wise cosine similarity CSSV gamma_k in [0, 1]
    head_key = find_last_linear_weight_key(initial_sd)
    w_glob_head = initial_sd[head_key].detach().float().cpu()
    client_heads = [sd[head_key].detach().float().cpu() - w_glob_head for sd in local_sds]
    head_mean = torch.stack(client_heads, dim=0).mean(dim=0)
    head_mean_norms = torch.norm(head_mean, p=2, dim=1)
    y12_shap: list[float] = []
    for head_i in client_heads:
        hi_norms = torch.norm(head_i, p=2, dim=1)
        valid_mask = (hi_norms >= 1e-12) & (head_mean_norms >= 1e-12)
        cssv = np.zeros(head_mean.shape[0], dtype=np.float64)
        if torch.any(valid_mask):
            cos_vals = F.cosine_similarity(head_i[valid_mask], head_mean[valid_mask], dim=1)
            cssv[valid_mask.numpy()] = cos_vals.numpy().astype(np.float64)
        y12_shap.append(float(np.mean(0.5 * (1.0 + cssv))))

    raw_matrix = [
        y1_disco,
        y2_imp,
        y3_la,
        y4_gbe,
        y5_a2w,
        y6_aaw,
        y7_aware,
        y8_awa,
        y9_mgda,
        y10_regsim,
        y11_fedcw,
        y12_shap,
    ]
    clean_matrix = [
        [round(float(v) if math.isfinite(float(v)) else 0.0, 6) for v in row]
        for row in raw_matrix
    ]
    return clean_matrix, round1_records


def compute_round1_extra_diagnostics(
    clients: list[ClientComboData],
    initial_sd: dict[str, torch.Tensor],
    round1_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute auxiliary Round-1 metadata (sample counts & pairwise gradient conflict stats)."""
    sample_counts = [int(c.num_train) for c in clients]
    k_clients = len(round1_records)
    if k_clients < 2:
        return {
            "client_sample_counts": sample_counts,
            "round1_conflict_rate": 0.0,
            "round1_mean_cos": 1.0,
        }

    g_flat = flatten_state_dict(initial_sd)
    deltas = torch.stack(
        [g_flat - flatten_state_dict(r["state_dict"]) for r in round1_records], dim=0
    )
    norms = torch.norm(deltas, p=2, dim=1, keepdim=True).clamp(min=1e-12)
    unit = deltas / norms
    cos_mat = (unit @ unit.T).cpu().numpy()
    tri_idx = np.triu_indices(k_clients, k=1)
    pair_cos = cos_mat[tri_idx]
    conflict_rate = float(np.mean(pair_cos < 0.0)) if pair_cos.size > 0 else 0.0
    mean_cos = float(np.mean(pair_cos)) if pair_cos.size > 0 else 1.0
    return {
        "client_sample_counts": sample_counts,
        "round1_conflict_rate": round(conflict_rate, 6),
        "round1_mean_cos": round(mean_cos, 6),
    }
