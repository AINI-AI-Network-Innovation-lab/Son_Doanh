"""Standalone demo for Group 07: Two-Level Hierarchical Dirichlet Partitioner."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import TwoLevelHierarchicalDirichletPartitioner
from shared.metrics import evaluate_partition, mean_hellinger_distance
from shared.mock_datasets import make_classification_dataset


def main() -> None:
    X, y = make_classification_dataset(n_samples=2400, n_classes=10, seed=42)
    partitioner = TwoLevelHierarchicalDirichletPartitioner(
        num_edges=3,
        clients_per_edge=4,
        alpha_server=0.3,
        alpha_client=0.5,
        min_samples=10,
        seed=42,
    )
    result = partitioner.partition(X=X, y=y)
    client_metrics = evaluate_partition(result.partitions, y=y, num_classes=10)
    edge_hd = mean_hellinger_distance(
        result.metadata["edge_partitions"], y=y, num_classes=10
    )

    assert int(client_metrics["total_samples"]) == len(y)
    assert result.num_clients == 12
    assert edge_hd > 0.25, f"Expected non-trivial inter-edge HD, got {edge_hd:.4f}"
    assert client_metrics["hd"] >= edge_hd, "Client-level HD should be >= inter-edge HD"

    print(
        f"[07_hierarchical_clustering/two_level_dirichlet] Edges=3 x 4 Clients=12 | "
        f"Inter-Edge_HD={edge_hd:.4f} | Client_HD={client_metrics['hd']:.4f} | "
        f"min_size={int(client_metrics['min_size'])}"
    )


if __name__ == "__main__":
    main()
