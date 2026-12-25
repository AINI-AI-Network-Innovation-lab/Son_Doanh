"""Registry of all 5 client-level data transforms (each defined in ``common/transforms/``)."""

from common.BaseTransform import BaseTransform
from common.transforms import (
    BrightnessContrastShiftTransform,
    GaussianNoiseTransform,
    HeterogeneousLabelNoiseTransform,
    IdentityTransform,
    RotationClustersTransform,
)

TRANSFORM: dict[str, BaseTransform] = {
    "identity": IdentityTransform(),
    "gaussian_noise_graded": GaussianNoiseTransform(std=0.1, max_std=0.16),
    "rotation_clusters": RotationClustersTransform(),
    "brightness_contrast_shift": BrightnessContrastShiftTransform(),
    "heterogeneous_label_noise": HeterogeneousLabelNoiseTransform(
        affected_frac=0.4, flip_prob=0.30, num_classes=10
    ),
}
