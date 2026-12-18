"""Unified dataset loading, Non-IID partitioning, caching, and label statistics."""

from collections import Counter
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, ToTensor

from common.dynamic_data.dataset import (
    CIFAR100_STATS_NORM,
    get_dataset_stats_norm,
    load_base_cifar10_train,
    load_cifar10_test_fast,
    normalize_dataset_name,
)
from common.dynamic_data.partitioners import part_classwise_dirichlet

_FDS_CACHE: dict[tuple[int, float, int], FederatedDataset] = {}
_PARTITION_CACHE: dict[
    tuple[str, int, int, float, int, float, bool, bool], tuple[Dataset, Dataset, list[int]]
] = {}
_CENTRAL_TEST_CACHE: dict[bool, Dataset] = {}
_STATIC_DIRICHLET_IDX_CACHE: dict[tuple[str, int, float, int], dict[int, np.ndarray]] = {}

CIFAR10_STD_NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
CIFAR10_STATS_NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
CIFAR10_TRANSFORMS = Compose([ToTensor(), Normalize(*CIFAR10_STD_NORM)])


class _CachedTensorDictDataset(Dataset):
    """In-memory CIFAR-10 dataset yielding ``{'img', 'label'}`` with optional fast tensor aug."""

    def __init__(
        self,
        images_float: torch.Tensor,
        labels: torch.Tensor,
        norm_mean: tuple[float, float, float],
        norm_std: tuple[float, float, float],
        augment: bool = False,
    ) -> None:
        self.labels = labels
        self.augment = augment
        mean = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)
        if augment:
            # Keep [0, 1] tensors so zero-padded crop happens before normalization.
            self.images = images_float
            self.mean = mean
            self.std = std
        else:
            self.images = (images_float - mean) / std
            self.mean = None
            self.std = None

    def __len__(self) -> int:
        return int(self.labels.size(0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img = self.images[idx]
        if self.augment:
            # Standard CIFAR-10 RandomCrop(32, padding=4) + RandomHorizontalFlip
            padded = F.pad(img, (4, 4, 4, 4), mode="constant", value=0.0)
            top = int(torch.randint(0, 9, (1,)).item())
            left = int(torch.randint(0, 9, (1,)).item())
            img = padded[:, top : top + 32, left : left + 32]
            if bool(torch.rand(1).item() < 0.5):
                img = torch.flip(img, dims=[2])
            img = (img - self.mean) / self.std
        return {"img": img, "label": self.labels[idx]}


def _hf_split_to_tensors(hf_split) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a HuggingFace CIFAR-10 split into float32 ``[N, 3, 32, 32]`` and labels."""
    to_tensor = ToTensor()
    imgs = torch.stack([to_tensor(item["img"]) for item in hf_split], dim=0)
    labels = torch.tensor(list(hf_split["label"]), dtype=torch.long)
    return imgs, labels


def compute_label_counts(labels: Iterable[int], num_classes: int = 10) -> np.ndarray:
    """Return raw per-class label counts array of shape ``(num_classes,)``."""
    counts = Counter(labels)
    return np.array([counts.get(i, 0) for i in range(num_classes)], dtype=np.int64)


def compute_label_distribution(labels: Iterable[int], num_classes: int = 10) -> np.ndarray:
    """Return normalized label frequency vector of shape ``(num_classes,)``."""
    counts = compute_label_counts(labels, num_classes=num_classes).astype(np.float64)
    total = float(counts.sum())
    if total == 0.0:
        return np.zeros(num_classes, dtype=np.float64)
    return counts / total


def compute_shannon_entropy(
    dist: np.ndarray, normalize: bool = True, eps: float = 1e-12
) -> float:
    """Compute Shannon entropy (optionally normalized to ``[0, 1]`` by ``log(C)``)."""
    probs = np.asarray(dist, dtype=np.float64)
    probs = probs[probs > 0]
    if probs.size == 0:
        return 0.0
    entropy = float(-np.sum(probs * np.log(np.clip(probs, eps, 1.0))))
    if normalize and dist.size > 1:
        return float(entropy / np.log(dist.size))
    return entropy


def load_cifar10_partition(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    alpha: float = 0.5,
    seed: int = 42,
    test_size: float = 0.2,
    augment: bool = False,
    cifar_stats: bool = False,
    dataset_name: str = "cifar10",
) -> tuple[DataLoader, DataLoader, list[int]]:
    """Load cached Dirichlet Non-IID CIFAR-10 / CIFAR-100 partition ``(trainloader, testloader, train_labels)``."""
    ds_name = normalize_dataset_name(dataset_name)
    use_stats = cifar_stats or augment
    part_key = (ds_name, partition_id, num_partitions, alpha, seed, test_size, augment, use_stats)

    if part_key not in _PARTITION_CACHE:
        if ds_name == "cifar10":
            fds_key = (num_partitions, alpha, seed)
            if fds_key not in _FDS_CACHE:
                partitioner = DirichletPartitioner(
                    num_partitions=num_partitions,
                    partition_by="label",
                    alpha=alpha,
                    min_partition_size=10,
                    self_balancing=False,
                    shuffle=True,
                    seed=seed,
                )
                _FDS_CACHE[fds_key] = FederatedDataset(
                    dataset="uoft-cs/cifar10",
                    partitioners={"train": partitioner},
                )
            partition = _FDS_CACHE[fds_key].load_partition(partition_id)
            split = partition.train_test_split(test_size=test_size, seed=seed)
            train_labels = list(split["train"]["label"])
            norm_mean, norm_std = CIFAR10_STATS_NORM if use_stats else CIFAR10_STD_NORM
            tr_imgs, tr_lbls = _hf_split_to_tensors(split["train"])
            te_imgs, te_lbls = _hf_split_to_tensors(split["test"])
        else:
            imgs_all, y_all, _ = load_base_cifar10_train(dataset_name=ds_name)
            idx_key = (ds_name, num_partitions, float(alpha), int(seed))
            if idx_key not in _STATIC_DIRICHLET_IDX_CACHE:
                _STATIC_DIRICHLET_IDX_CACHE[idx_key] = part_classwise_dirichlet(
                    y_all, None, num_partitions, int(seed), {"alpha": float(alpha), "min_size": 10}
                )
            c_idx = _STATIC_DIRICHLET_IDX_CACHE[idx_key][partition_id]
            rng_sp = np.random.default_rng(int(seed) + partition_id * 17)
            perm = rng_sp.permutation(c_idx)
            n_val = max(1, int(round(len(perm) * test_size)))
            if len(perm) - n_val < 2:
                n_val = max(0, len(perm) - 2)
            te_idx, tr_idx = perm[:n_val], perm[n_val:]
            tr_imgs = imgs_all[tr_idx].clone()
            tr_lbls = torch.as_tensor(y_all[tr_idx], dtype=torch.long)
            te_imgs = imgs_all[te_idx].clone()
            te_lbls = torch.as_tensor(y_all[te_idx], dtype=torch.long)
            train_labels = y_all[tr_idx].tolist()
            norm_mean, norm_std = get_dataset_stats_norm(ds_name) if use_stats else CIFAR10_STD_NORM

        train_ds = _CachedTensorDictDataset(
            tr_imgs, tr_lbls, norm_mean, norm_std, augment=augment
        )
        test_ds = _CachedTensorDictDataset(
            te_imgs, te_lbls, norm_mean, norm_std, augment=False
        )
        _PARTITION_CACHE[part_key] = (train_ds, test_ds, train_labels)

    train_ds, test_ds, train_labels = _PARTITION_CACHE[part_key]
    trainloader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_ds, batch_size=batch_size)
    return trainloader, testloader, train_labels


def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    alpha: float = 0.5,
    seed: int = 42,
    test_size: float = 0.2,
    augment: bool = False,
    cifar_stats: bool = False,
    dynamic_partition: bool = False,
    server_round: int = 1,
    schedule_mode: str = "random",
    dataset_name: str = "cifar10",
) -> tuple[DataLoader, DataLoader, list[int]]:
    """Unified CIFAR-10 / CIFAR-100 loader supporting both static and per-round dynamic partitioning."""
    if dynamic_partition:
        from common.dynamic_data import load_dynamic_cifar10_partition

        trainloader, testloader, train_labels, _ = load_dynamic_cifar10_partition(
            partition_id=partition_id,
            num_partitions=num_partitions,
            batch_size=batch_size,
            server_round=server_round,
            base_seed=seed,
            schedule_mode=schedule_mode,
            alpha=alpha,
            test_size=test_size,
            augment=augment,
            cifar_stats=cifar_stats,
            dataset_name=dataset_name,
        )
        return trainloader, testloader, train_labels

    return load_cifar10_partition(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha,
        seed=seed,
        test_size=test_size,
        augment=augment,
        cifar_stats=cifar_stats,
        dataset_name=dataset_name,
    )


def load_cifar10_centralized(
    batch_size: int = 128,
    cifar_stats: bool = False,
    dataset_name: str = "cifar10",
) -> DataLoader:
    """Load cached centralized CIFAR-10 / CIFAR-100 test set for global server evaluation."""
    ds_name = normalize_dataset_name(dataset_name)
    if ds_name != "cifar10":
        return load_cifar10_test_fast(
            batch_size=batch_size, cifar_stats=cifar_stats, dataset_name=ds_name
        )
    if cifar_stats not in _CENTRAL_TEST_CACHE:
        test_dataset = load_dataset("uoft-cs/cifar10", split="test")
        norm_mean, norm_std = CIFAR10_STATS_NORM if cifar_stats else CIFAR10_STD_NORM
        imgs, lbls = _hf_split_to_tensors(test_dataset)
        _CENTRAL_TEST_CACHE[cifar_stats] = _CachedTensorDictDataset(
            imgs, lbls, norm_mean, norm_std, augment=False
        )
    return DataLoader(_CENTRAL_TEST_CACHE[cifar_stats], batch_size=batch_size)
