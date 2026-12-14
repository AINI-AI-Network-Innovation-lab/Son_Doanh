"""Standalone demo for Group 04: Label-Free Embedding Clustering (FDS)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import FDSEmbeddingPartitioner
from shared.metrics import evaluate_partition, mean_hellinger_distance
from shared.mock_datasets import make_image_embedding_dataset


def main() -> None:
    embeddings, y, domain_ids = make_image_embedding_dataset(
        n_samples=1500, n_classes=10, n_domains=5, emb_dim=32, seed=42
    )
    partitioner = FDSEmbeddingPartitioner(
        num_clients=10, n_clusters=5, alpha=0.15, seed=42
    )
    result = partitioner.partition(X=embeddings, y=None)  # Label-free!

    label_metrics = evaluate_partition(result.partitions, y=y, num_classes=10)
    domain_hd = mean_hellinger_distance(result.partitions, y=domain_ids, num_classes=5)
    cluster_hd = mean_hellinger_distance(
        result.partitions, y=result.metadata["cluster_ids"], num_classes=5
    )

    assert int(label_metrics["total_samples"]) == len(y)
    assert domain_hd > 0.40, f"Expected strong Domain/Feature HD, got {domain_hd:.4f}"

    print(
        f"[04_feature_distribution_skew/fds_embedding_clustering] K={result.num_clients} | "
        f"Domain_HD={domain_hd:.4f} | Cluster_HD={cluster_hd:.4f} | "
        f"Label_HD={label_metrics['hd']:.4f} (label-free)"
    )


if __name__ == "__main__":
    main()
