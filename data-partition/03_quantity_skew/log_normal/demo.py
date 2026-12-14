"""Standalone demo for Group 03: Log-Normal Quantity Split."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import LogNormalQuantityPartitioner
from shared.metrics import evaluate_partition
from shared.mock_datasets import make_classification_dataset


def main() -> None:
    X, y = make_classification_dataset(n_samples=2000, n_classes=10, seed=42)
    partitioner = LogNormalQuantityPartitioner(num_clients=10, sigma=0.9, min_samples=15, seed=42)
    result = partitioner.partition(X=X, y=y)
    metrics = evaluate_partition(result.partitions, y=y, num_classes=10)

    assert int(metrics["total_samples"]) == len(y)
    assert metrics["min_size"] >= 15
    assert metrics["cv_size"] > 0.4, f"Expected significant Quantity Skew CV, got {metrics['cv_size']:.4f}"

    print(
        f"[03_quantity_skew/log_normal] K={result.num_clients} | sigma=0.9 | "
        f"min={int(metrics['min_size'])} | max={int(metrics['max_size'])} | "
        f"CV(|D_k|)={metrics['cv_size']:.4f} | Gini={metrics['gini_size']:.4f} | "
        f"Label_HD={metrics['hd']:.4f}"
    )


if __name__ == "__main__":
    main()
