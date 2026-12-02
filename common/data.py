"""Unified dataset loading, Non-IID partitioning, and label statistics."""

from collections import Counter
from typing import Iterable

import numpy as np
from datasets import load_dataset
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

_FDS_CACHE: dict[tuple[int, float, int], FederatedDataset] = {}

CIFAR10_TRANSFORMS = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


def _apply_cifar_transforms(batch: dict) -> dict:
    batch["img"] = [CIFAR10_TRANSFORMS(img) for img in batch["img"]]
    return batch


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
) -> tuple[DataLoader, DataLoader, list[int]]:
    """Load a Dirichlet Non-IID CIFAR-10 partition and return ``(trainloader, testloader, train_labels)``."""
    cache_key = (num_partitions, alpha, seed)
    if cache_key not in _FDS_CACHE:
        partitioner = DirichletPartitioner(
            num_partitions=num_partitions,
            partition_by="label",
            alpha=alpha,
            min_partition_size=10,
            self_balancing=False,
            shuffle=True,
            seed=seed,
        )
        _FDS_CACHE[cache_key] = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )

    partition = _FDS_CACHE[cache_key].load_partition(partition_id)
    split = partition.train_test_split(test_size=test_size, seed=seed)
    train_labels = list(split["train"]["label"])

    split = split.with_transform(_apply_cifar_transforms)
    trainloader = DataLoader(split["train"], batch_size=batch_size, shuffle=True)
    testloader = DataLoader(split["test"], batch_size=batch_size)
    return trainloader, testloader, train_labels


def load_cifar10_centralized(batch_size: int = 128) -> DataLoader:
    """Load the centralized CIFAR-10 test set for global server evaluation."""
    test_dataset = load_dataset("uoft-cs/cifar10", split="test")
    dataset = test_dataset.with_format("torch").with_transform(_apply_cifar_transforms)
    return DataLoader(dataset, batch_size=batch_size)
