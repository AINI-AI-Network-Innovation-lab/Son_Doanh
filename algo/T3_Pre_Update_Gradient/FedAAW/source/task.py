"""Model, dataset, and pre-update gradient norm helpers for FedAAW.

Reference PDF: Algorithm/Algorithm-Federated Learning/FedAAW.pdf
"""

from common.data import (
    load_cifar10_centralized as load_centralized_dataset,
    load_cifar10_partition as load_data,
)
from common.models import SimpleCNN as Net
from common.training import (
    compute_full_batch_grad_norm_sq,
    get_device,
    test_model as test,
    train_ce as train,
)

__all__ = [
    "Net",
    "compute_full_batch_grad_norm_sq",
    "get_device",
    "load_centralized_dataset",
    "load_data",
    "test",
    "train",
]
