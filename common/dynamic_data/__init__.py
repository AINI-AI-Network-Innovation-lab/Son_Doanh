"""Modular per-round dynamic Non-IID partitioning and transformation package."""

from common.dynamic_data.contracts import (
    ClientRawSplit,
    PartitionFn,
    TransformFn,
    validate_partition_output,
    validate_transform_output,
)
from common.dynamic_data.dataset import (
    CIFAR100_STATS_NORM,
    CIFAR10_STATS_NORM,
    CIFAR10_STD_NORM,
    DATASET_NUM_CLASSES,
    SUPPORTED_DATASETS,
    RoundDynamicDataset,
    get_dataset_num_classes,
    get_dataset_stats_norm,
    load_base_cifar10_train,
    load_base_cifar_train,
    load_cifar10_test_fast,
    load_cifar_test_fast,
    normalize_dataset_name,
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
    "CIFAR100_STATS_NORM",
    "CIFAR10_STATS_NORM",
    "CIFAR10_STD_NORM",
    "ClientRawSplit",
    "DATASET_NUM_CLASSES",
    "PARTITION_LIST",
    "PARTITION_REGISTRY",
    "PartitionFn",
    "RoundDynamicDataset",
    "SUPPORTED_DATASETS",
    "TRANSFORM_LIST",
    "TRANSFORM_REGISTRY",
    "TransformFn",
    "compute_partition_stats",
    "get_dataset_num_classes",
    "get_dataset_stats_norm",
    "load_base_cifar10_train",
    "load_base_cifar_train",
    "load_cifar10_test_fast",
    "load_cifar_test_fast",
    "load_dynamic_cifar10_partition",
    "normalize_dataset_name",
    "select_round_strategy",
    "validate_partition_output",
    "validate_transform_output",
]
