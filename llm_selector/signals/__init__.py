"""Modular signal computation submodules for the 16 pre-aggregation FL client signals."""

from llm_selector.signals.feature_geometry import (
    compute_vendi_and_rff_sketch,
    get_public_rff_omega,
    make_20d_scaling_tensors,
)
from llm_selector.signals.image_stats import compute_image_stats_and_raw20
from llm_selector.signals.knn_disagreement import compute_knn_disagreement
from llm_selector.signals.label_shape import (
    compute_label_shape_signals,
    sample_haar_orthogonal_matrix,
)
from llm_selector.signals.peer_alignment import compute_peer_alignment_signals
from llm_selector.signals.pre_update_loss import compute_pre_update_loss_signal
from llm_selector.signals.specs import (
    CLIENT_SIGNAL_SPECS,
    DEFAULT_CLIENT_SKETCH_SEED,
    LOG_IR_CAP,
    LOG_N_EFF_REF,
    PRIVACY_MIN_CLASS_COUNT,
    PUBLIC_RFF_HALF_DIM,
    PUBLIC_RFF_SEED,
    PUBLIC_RFF_SIGMA,
    SIGNAL_NAMES,
    SIGNAL_SPEC_BY_NAME,
    ClientSignalSpec,
    get_signal_catalog_dicts,
)
from llm_selector.signals.splits import (
    DATASET_HF_MAP,
    build_client_train_splits,
    load_hf_dataset_split,
    resolve_device,
)

__all__ = [
    "CLIENT_SIGNAL_SPECS",
    "ClientSignalSpec",
    "DATASET_HF_MAP",
    "DEFAULT_CLIENT_SKETCH_SEED",
    "LOG_IR_CAP",
    "LOG_N_EFF_REF",
    "PRIVACY_MIN_CLASS_COUNT",
    "PUBLIC_RFF_HALF_DIM",
    "PUBLIC_RFF_SEED",
    "PUBLIC_RFF_SIGMA",
    "SIGNAL_NAMES",
    "SIGNAL_SPEC_BY_NAME",
    "build_client_train_splits",
    "compute_image_stats_and_raw20",
    "compute_knn_disagreement",
    "compute_label_shape_signals",
    "compute_peer_alignment_signals",
    "compute_pre_update_loss_signal",
    "compute_vendi_and_rff_sketch",
    "get_public_rff_omega",
    "get_signal_catalog_dicts",
    "load_hf_dataset_split",
    "make_20d_scaling_tensors",
    "resolve_device",
    "sample_haar_orthogonal_matrix",
]
