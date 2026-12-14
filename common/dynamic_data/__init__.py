"""Modular per-round dynamic Non-IID partitioning and transformation package."""

from common.dynamic_data.contracts import (
    ClientRawSplit,
    PartitionFn,
    TransformFn,
    validate_partition_output,
    validate_transform_output,
)
from common.dynamic_data.dataset import (
    CIFAR10_STATS_NORM,
    CIFAR10_STD_NORM,
    RoundDynamicDataset,
    load_base_cifar10_train,
    load_cifar10_test_fast,
)
from common.dynamic_data.partitioners import (
    PARTITION_LIST,
    PARTITION_REGISTRY,
    compute_partition_stats,
)
from common.dynamic_data.pipeline import (
    load_dynamic_cifar10_partition,
    select_round_strategy,
)
from common.dynamic_data.transforms import TRANSFORM_LIST, TRANSFORM_REGISTRY

__all__ = [
    "CIFAR10_STATS_NORM",
    "CIFAR10_STD_NORM",
    "ClientRawSplit",
    "PARTITION_LIST",
    "PARTITION_REGISTRY",
    "PartitionFn",
    "RoundDynamicDataset",
    "TRANSFORM_LIST",
    "TRANSFORM_REGISTRY",
    "TransformFn",
    "compute_partition_stats",
    "load_base_cifar10_train",
    "load_cifar10_test_fast",
    "load_dynamic_cifar10_partition",
    "select_round_strategy",
    "validate_partition_output",
    "validate_transform_output",
]
