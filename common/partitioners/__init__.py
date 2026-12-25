"""11 Horizontal FL partitioners, each in its own module."""

from common.partitioners.balanced_iid import IidPartitioner
from common.partitioners.classwise_dirichlet import ClasswiseDirichletPartitioner
from common.partitioners.coupled_qty_label import CoupledQtyLabelPartitioner
from common.partitioners.dirichlet_sinkhorn import DirichletSinkhornPartitioner
from common.partitioners.fds_embedding import FdsEmbeddingPartitioner
from common.partitioners.inner_dirichlet import InnerDirichletPartitioner
from common.partitioners.left_tail_overfit import LeftTailOverfitPartitioner
from common.partitioners.log_normal_quantity import LogNormalQuantityPartitioner
from common.partitioners.majority_skew import MajoritySkewPartitioner
from common.partitioners.pathological_k2 import PathologicalK2Partitioner
from common.partitioners.rare_class_isolated import RareClassIsolatedPartitioner

__all__ = [
    "ClasswiseDirichletPartitioner",
    "CoupledQtyLabelPartitioner",
    "DirichletSinkhornPartitioner",
    "FdsEmbeddingPartitioner",
    "IidPartitioner",
    "InnerDirichletPartitioner",
    "LeftTailOverfitPartitioner",
    "LogNormalQuantityPartitioner",
    "MajoritySkewPartitioner",
    "PathologicalK2Partitioner",
    "RareClassIsolatedPartitioner",
]
