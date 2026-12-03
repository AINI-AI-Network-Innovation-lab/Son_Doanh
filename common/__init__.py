"""Shared utilities for Federated Learning algorithms in this repository."""

from common.app_utils import (
    run_server_app,
    standard_client_evaluate,
    standard_client_train,
    standard_global_evaluate,
)
from common.data import (
    compute_label_counts,
    compute_label_distribution,
    compute_shannon_entropy,
    load_cifar10_centralized,
    load_cifar10_partition,
)
from common.models import (
    ContrastiveCNN,
    ConvBlock,
    ResNet18CIFAR,
    ResNet20,
    SimpleCNN,
    SplitLayerCNN,
    get_model_class,
)
from common.strategy_base import StatefulGlobalStrategy, WeightedFedAvg
from common.training import (
    apply_flat_update,
    compute_full_batch_grad_norm_sq,
    find_last_linear_weight_key,
    flatten_state_dict,
    get_device,
    state_dict_l1_distance,
    state_dict_l2_distance,
    test_model,
    train_ce,
    weighted_state_dict_average,
)

__all__ = [
    "ContrastiveCNN",
    "ConvBlock",
    "ResNet18CIFAR",
    "ResNet20",
    "SimpleCNN",
    "SplitLayerCNN",
    "StatefulGlobalStrategy",
    "WeightedFedAvg",
    "apply_flat_update",
    "compute_full_batch_grad_norm_sq",
    "compute_label_counts",
    "compute_label_distribution",
    "compute_shannon_entropy",
    "find_last_linear_weight_key",
    "flatten_state_dict",
    "get_device",
    "get_model_class",
    "load_cifar10_centralized",
    "load_cifar10_partition",
    "run_server_app",
    "standard_client_evaluate",
    "standard_client_train",
    "standard_global_evaluate",
    "state_dict_l1_distance",
    "state_dict_l2_distance",
    "test_model",
    "train_ce",
    "weighted_state_dict_average",
]
