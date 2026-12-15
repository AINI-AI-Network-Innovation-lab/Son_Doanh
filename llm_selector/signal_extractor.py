"""Fast tensor loaders and Round-1 paper-exact client signal extractor for T1, T2, T3 (Y = [Y1..Y6])."""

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
    """Pre-built train/val loaders and verbatim T1 label signals for one client k."""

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


def build_combo_client_data(
    partition_name: str,
    transform_name: str,
    seed: int,
    num_partitions: int = 10,
    batch_size: int = 256,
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

    # FedLA Alg. 1 exact formula: W(c_i) = sum_{j: S(l_j) > 0} S(c_i, l_j) / S(l_j)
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
) -> tuple[list[list[float]], list[dict[str, Any]], dict[str, Any]]:
    """Run Round 1 across all `K` clients and extract paper-exact `Y = [Y1..Y6]` (6 x K).

    Every row of `Y` is computed strictly per its original paper:
      - Y1 (FedDisco) : L1 label distribution discrepancy d_k
      - Y2 (FedImp)   : normalized Shannon label entropy S_k
      - Y3 (FedLA)    : Alg. 1 label-share score W(c_k) from client label_counts S(c_k, l_j)
      - Y4 (FedGBE)   : Hellinger generalization bound disagreement eta_k on global w_0
      - Y5 (FedA2W)   : local training Cross-Entropy loss l_k
      - Y6 (FedAAW)   : pre-SGD full-batch squared gradient norm ||grad F_k(w_0)||_2^2
    """
    y1_disco: list[float] = []
    y2_imp: list[float] = []
    y3_la: list[float] = []
    y4_gbe: list[float] = []
    y5_a2w: list[float] = []
    y6_aaw: list[float] = []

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

    raw_matrix = [
        y1_disco,
        y2_imp,
        y3_la,
        y4_gbe,
        y5_a2w,
        y6_aaw,
    ]
    clean_matrix = [
        [round(float(v) if math.isfinite(float(v)) else 0.0, 6) for v in row]
        for row in raw_matrix
    ]
    client_reported_meta = {
        "client_num_examples": [int(c.num_train) for c in clients],
        "client_label_counts": [list(c.label_counts) for c in clients],
    }
    return clean_matrix, round1_records, client_reported_meta
