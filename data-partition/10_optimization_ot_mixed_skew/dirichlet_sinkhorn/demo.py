"""Standalone demo for Group 10: Dirichlet-Sinkhorn (IPF / DSCA 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import DirichletSinkhornPartitioner
from shared.metrics import evaluate_partition
from shared.mock_datasets import make_classification_dataset


def main() -> None:
    X, y = make_classification_dataset(n_samples=2000, n_classes=10, seed=42)
    partitioner = DirichletSinkhornPartitioner(num_clients=10, alpha=0.15, seed=42)
    result = partitioner.partition(X=X, y=y)
    metrics = evaluate_partition(result.partitions, y=y, num_classes=10)

    assert int(metrics["total_samples"]) == len(y), "Must utilize 100% of samples"
    assert metrics["cv_size"] < 1e-9, f"Sinkhorn must yield exact equal sizes, got CV={metrics['cv_size']}"
    assert metrics["hd"] > 0.40, f"Expected strong Label Skew HD, got {metrics['hd']:.4f}"

    print(
        f"[10_optimization_ot_mixed_skew/dirichlet_sinkhorn] K={result.num_clients} | "
        f"iters={result.metadata['sinkhorn_iters']} | HD={metrics['hd']:.4f} | "
        f"EMD={metrics['emd_l1']:.4f} | CV(|D_k|)={metrics['cv_size']:.6f} (exact equal-size)"
    )


if __name__ == "__main__":
    main()
