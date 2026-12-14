"""Standalone demo for Group 12: Louvain Community Subgraph Partitioner."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import LouvainSubgraphPartitioner
from shared.metrics import evaluate_partition
from shared.mock_datasets import make_community_graph_dataset


def main() -> None:
    G, X, y = make_community_graph_dataset(
        n_communities=6, nodes_per_comm=50, n_classes=6, seed=42
    )
    partitioner = LouvainSubgraphPartitioner(num_clients=6, resolution=1.0, seed=42)
    result = partitioner.partition(X=X, y=y, graph=G)
    metrics = evaluate_partition(result.partitions, y=y, num_classes=6)

    assert int(metrics["total_samples"]) == G.number_of_nodes()
    assert result.num_clients == 6
    assert result.metadata["cross_edges_cut"] > 0

    print(
        f"[12_graph_multimodal_fl/louvain_subgraph_fl] K=6 | Nodes={G.number_of_nodes()} | "
        f"CrossEdgesCut={result.metadata['cross_edges_cut']}/{result.metadata['total_edges']} "
        f"({result.metadata['cross_edge_ratio']:.1%}) | "
        f"Homophily={result.metadata['mean_subgraph_homophily']:.3f} | "
        f"Label_HD={metrics['hd']:.4f}"
    )


if __name__ == "__main__":
    main()
