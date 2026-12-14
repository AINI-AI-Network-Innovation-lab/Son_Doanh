"""Standalone demo for Group 08: Staggered Class-Incremental Temporal FL."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import StaggeredClassIncrementalPartitioner
from shared.metrics import evaluate_partition, mean_hellinger_distance
from shared.mock_datasets import make_classification_dataset


def main() -> None:
    X, y = make_classification_dataset(n_samples=2000, n_classes=10, seed=42)
    partitioner = StaggeredClassIncrementalPartitioner(
        num_clients=10, num_phases=5, alpha=0.5, active_client_ratio=0.8, seed=42
    )
    result = partitioner.partition(X=X, y=y)
    cum_metrics = evaluate_partition(result.partitions, y=y, num_classes=10)
    phase_parts = result.metadata["phase_partitions"]
    phase_hds = [
        mean_hellinger_distance(phase_parts[t], y=y, num_classes=10)
        for t in range(result.metadata["num_phases"])
    ]

    assert int(cum_metrics["total_samples"]) == len(y)
    assert all(hd > 0.70 for hd in phase_hds), "Each disjoint phase should have high HD vs global"

    print(
        f"[08_temporal_continual_fl/staggered_class_incremental] K=10 | T=5 phases | "
        f"Total={int(cum_metrics['total_samples'])} | "
        f"Mean_Phase_HD={sum(phase_hds)/len(phase_hds):.4f} | "
        f"Phase0_Classes={result.metadata['phase_class_groups'][0]}"
    )


if __name__ == "__main__":
    main()
