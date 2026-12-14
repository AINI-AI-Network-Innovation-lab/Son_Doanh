"""Standalone demo for Group 01: Balanced IID Partitioner."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import BalancedIIDPartitioner
from shared.metrics import evaluate_partition
from shared.mock_datasets import make_classification_dataset


def main() -> None:
    X, y = make_classification_dataset(n_samples=2000, n_classes=10, seed=42)
    partitioner = BalancedIIDPartitioner(num_clients=10, shuffle=True, seed=42)
    result = partitioner.partition(X=X, y=y)
    metrics = evaluate_partition(result.partitions, y=y, num_classes=10)

    assert int(metrics["total_samples"]) == len(y)
    assert metrics["cv_size"] < 1e-6, "Balanced IID must have equal client sizes"
    assert metrics["hd"] < 0.15, f"Expected low HD for IID, got {metrics['hd']:.4f}"

    print(
        f"[01_iid_baseline/balanced_iid] K={result.num_clients} | "
        f"N={int(metrics['total_samples'])} | HD={metrics['hd']:.4f} | "
        f"EMD={metrics['emd_l1']:.4f} | CV(|D_k|)={metrics['cv_size']:.4f} | "
        f"H_norm={metrics['entropy_norm']:.4f}"
    )


if __name__ == "__main__":
    main()
