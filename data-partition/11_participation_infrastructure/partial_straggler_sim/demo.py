"""Standalone demo for Group 11: Partial Participation & Straggler Simulator."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import PartialStragglerPartitioner
from shared.metrics import evaluate_partition
from shared.mock_datasets import make_classification_dataset


def main() -> None:
    X, y = make_classification_dataset(n_samples=2000, n_classes=10, seed=42)
    partitioner = PartialStragglerPartitioner(
        num_clients=20,
        alpha=0.2,
        participation_rate=0.2,
        straggler_rate=0.5,
        dropout_prob=0.25,
        num_rounds=10,
        seed=42,
    )
    result = partitioner.partition(X=X, y=y)
    metrics = evaluate_partition(result.partitions, y=y, num_classes=10)
    mean_r_hd = result.metadata["mean_round_effective_hd"]

    assert int(metrics["total_samples"]) == len(y)
    assert len(result.metadata["round_schedules"]) == 10
    assert mean_r_hd > 0.25, f"Expected non-zero effective round HD drift, got {mean_r_hd:.4f}"

    print(
        f"[11_participation_infrastructure/partial_straggler_sim] K=20 | k_r=0.2 | "
        f"stragglers=50% | Static_HD={metrics['hd']:.4f} | "
        f"Mean_Round_Effective_HD={mean_r_hd:.4f}"
    )


if __name__ == "__main__":
    main()
