"""Standalone demo for Group 09: Vertical FL Feature-Importance Column Splitter."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from partitioner import VerticalImportancePartitioner
from shared.mock_datasets import make_tabular_vfl_dataset


def main() -> None:
    X, y, feature_names = make_tabular_vfl_dataset(
        n_samples=1500, n_features=20, n_informative=8, seed=42
    )
    partitioner = VerticalImportancePartitioner(
        num_clients=4, alpha=0.4, active_party_id=0, seed=42
    )
    result = partitioner.partition(X=X, y=y)

    all_cols = sorted(int(c) for cols in result.partitions.values() for c in cols)
    assert all_cols == list(range(X.shape[1])), "Every feature column must be assigned exactly once"
    assert all(len(cols) >= 1 for cols in result.partitions.values())

    shares = result.metadata["achieved_importance_shares"]
    print(
        f"[09_vertical_fl_ftl/shapley_importance_vfl] Parties=4 (Active=0) | "
        f"Features=20 | ColCounts={[len(v) for v in result.partitions.values()]} | "
        f"ImpShares={[round(float(s), 3) for s in shares]} | "
        f"ImpCV={result.metadata['importance_cv']:.4f}"
    )


if __name__ == "__main__":
    main()
