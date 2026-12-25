"""Registry of all 11 Horizontal FL partitioners (each defined in ``common/partitioners/``)."""

from common.BasePartitioner import BasePartitioner
from common.partitioners import (
    ClasswiseDirichletPartitioner,
    CoupledQtyLabelPartitioner,
    DirichletSinkhornPartitioner,
    FdsEmbeddingPartitioner,
    IidPartitioner,
    InnerDirichletPartitioner,
    LeftTailOverfitPartitioner,
    LogNormalQuantityPartitioner,
    MajoritySkewPartitioner,
    PathologicalK2Partitioner,
    RareClassIsolatedPartitioner,
)

PARTITIONERS: dict[str, BasePartitioner] = {
    "balanced_iid": IidPartitioner(),
    "inner_dirichlet": InnerDirichletPartitioner(alpha=0.3),
    "classwise_dirichlet": ClasswiseDirichletPartitioner(alpha=0.25, min_size=20),
    "pathological_k2": PathologicalK2Partitioner(classes_per_client=2),
    "majority_skew": MajoritySkewPartitioner(),
    "rare_class_isolated": RareClassIsolatedPartitioner(),
    "log_normal_quantity": LogNormalQuantityPartitioner(sigma=0.85, min_size=50),
    "coupled_qty_label": CoupledQtyLabelPartitioner(),
    "fds_embedding": FdsEmbeddingPartitioner(n_clusters=6, alpha=0.2),
    "dirichlet_sinkhorn": DirichletSinkhornPartitioner(alpha=0.2),
    "left_tail_overfit": LeftTailOverfitPartitioner(alpha=0.5, max_tail_samples=40),
}
