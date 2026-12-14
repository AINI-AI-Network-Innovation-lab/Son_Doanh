"""Standalone demo for Group 06: Entity-Keyed Natural Partitioner (FLamby / FeTS++)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import EntityKeyedNaturalPartitioner
from shared.metrics import evaluate_partition
from shared.mock_datasets import make_entity_keyed_dataset


def main() -> None:
    X, y, entity_ids, covariate = make_entity_keyed_dataset(
        n_entities=10, n_classes=6, seed=42
    )
    partitioner = EntityKeyedNaturalPartitioner(
        min_samples=20, split_top_k_entities=2, seed=42
    )
    result = partitioner.partition(
        X=X, y=y, entity_ids=entity_ids, covariate=covariate
    )
    metrics = evaluate_partition(result.partitions, y=y, num_classes=6)

    assert int(metrics["total_samples"]) == len(y)
    assert result.num_clients == 12, f"Expected 10 + 2 split clients, got {result.num_clients}"

    print(
        f"[06_natural_realistic_partition/entity_keyed_natural] "
        f"Entities=10 -> Clients={result.num_clients} (FeTS++ top-2 split) | "
        f"HD={metrics['hd']:.4f} | CV(|D_k|)={metrics['cv_size']:.4f} | "
        f"Gini={metrics['gini_size']:.4f}"
    )


if __name__ == "__main__":
    main()
