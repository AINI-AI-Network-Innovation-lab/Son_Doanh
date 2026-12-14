"""Standalone demo for Group 05: Cluster-wise Label Swapping (Concept Shift)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import ClusterLabelSwappingPartitioner
from shared.metrics import evaluate_partition
from shared.mock_datasets import make_classification_dataset


def main() -> None:
    X, y = make_classification_dataset(n_samples=2000, n_classes=10, seed=42)
    partitioner = ClusterLabelSwappingPartitioner(
        num_clients=9, num_clusters=3, num_swapped_pairs=2, seed=42
    )
    result = partitioner.partition(X=X, y=y)
    metrics = evaluate_partition(result.partitions, y=y, num_classes=10)
    conflict = result.metadata["mean_label_conflict_rate"]

    assert int(metrics["total_samples"]) == len(y)
    assert metrics["hd"] < 0.15, "Feature/marginal split should remain near-IID"
    assert conflict > 0.20, f"Expected substantial P(y|x) conflict, got {conflict:.4f}"

    print(
        f"[05_concept_shift/cluster_label_swapping] K={result.num_clients} | "
        f"Clusters=3 | Marginal_HD={metrics['hd']:.4f} | "
        f"Concept_Conflict_Rate={conflict:.2%}"
    )


if __name__ == "__main__":
    main()
