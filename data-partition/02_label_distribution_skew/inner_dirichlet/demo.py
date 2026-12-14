"""Standalone demo for Group 02: Client-wise / Inner Dirichlet Partitioner."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import InnerDirichletPartitioner
from shared.metrics import evaluate_partition
from shared.mock_datasets import make_classification_dataset


def main() -> None:
    X, y = make_classification_dataset(n_samples=2000, n_classes=10, seed=42)
    partitioner = InnerDirichletPartitioner(num_clients=10, alpha=0.2, seed=42)
    result = partitioner.partition(X=X, y=y)
    metrics = evaluate_partition(result.partitions, y=y, num_classes=10)

    assert int(metrics["total_samples"]) == len(y)
    assert metrics["cv_size"] < 1e-6, "Inner Dirichlet must keep equal client sizes"
    assert metrics["hd"] > 0.35, f"Expected strong Label Skew HD, got {metrics['hd']:.4f}"

    print(
        f"[02_label_distribution_skew/inner_dirichlet] K={result.num_clients} | "
        f"alpha=0.2 | HD={metrics['hd']:.4f} | EMD={metrics['emd_l1']:.4f} | "
        f"CV(|D_k|)={metrics['cv_size']:.4f} | EffClasses={metrics['mean_eff_classes']:.2f}/10"
    )


if __name__ == "__main__":
    main()
