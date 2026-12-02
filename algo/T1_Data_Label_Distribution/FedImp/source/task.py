"""Model, dataset partitioning, and label-entropy helpers for FedImp.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedImp.pdf
"""

from common.data import (
    compute_label_distribution,
    compute_shannon_entropy,
    load_cifar10_centralized,
    load_cifar10_partition,
)
from common.models import SimpleCNN as Net
from common.training import get_device, test_model, train_ce

__all__ = [
    "Net",
    "compute_label_distribution",
    "compute_shannon_entropy",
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
