"""Shared interfaces, Non-IID metrics, and lightweight mock datasets."""

from .base import BasePartitioner, PartitionResult
from .metrics import (
    client_label_distributions,
    effective_num_classes,
    emd_l1_distance,
    evaluate_partition,
    hellinger_distance,
    jensen_shannon_divergence,
    mean_emd_l1,
    mean_hellinger_distance,
    mean_jsd,
    mean_normalized_entropy,
    quantity_cv,
    quantity_gini,
    shannon_entropy,
)

__all__ = [
    "BasePartitioner",
    "PartitionResult",
    "client_label_distributions",
    "effective_num_classes",
    "emd_l1_distance",
    "evaluate_partition",
    "hellinger_distance",
    "jensen_shannon_divergence",
    "mean_emd_l1",
    "mean_hellinger_distance",
    "mean_jsd",
    "mean_normalized_entropy",
    "quantity_cv",
    "quantity_gini",
    "shannon_entropy",
]
