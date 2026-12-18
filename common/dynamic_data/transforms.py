"""List 2: 5 client-level post-partition transforms (TRANSFORM_LIST / TRANSFORM_REGISTRY)."""

from __future__ import annotations

import numpy as np
import torch

from common.dynamic_data.contracts import TransformFn
from common.dynamic_data.dataset import get_active_num_classes


def tf_identity(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    del cid, K, seed
    return imgs, labels


def tf_gaussian_noise_graded(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    sigma = 0.16 * ((cid + 1) / max(1, K))
    gen = torch.Generator().manual_seed(seed + cid * 37)
    noise = torch.randn(imgs.shape, generator=gen, dtype=imgs.dtype) * sigma
    return torch.clamp(imgs + noise, 0.0, 1.0), labels


def tf_rotation_clusters(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    del K, seed
    rot_k = cid % 4
    if rot_k == 0:
        return imgs, labels
    return torch.rot90(imgs, k=rot_k, dims=[2, 3]).contiguous(), labels


def tf_brightness_contrast_shift(
    imgs: torch.Tensor, labels: np.ndarray, cid: int, K: int, seed: int
) -> tuple[torch.Tensor, np.ndarray]:
    del seed
    frac = (cid / max(1, K - 1)) - 0.5  # in [-0.5, +0.5]
    contrast = 1.0 + 0.5 * frac  # [0.75, 1.25]
    brightness = 0.25 * frac  # [-0.125, +0.125]
    shifted = (imgs - 0.5) * contrast + 0.5 + brightness
    return torch.clamp(shifted, 0.0, 1.0), labels


def tf_heterogeneous_label_noise(
    imgs: torch.Tensor,
    labels: np.ndarray,
    cid: int,
    K: int,
    seed: int,
    num_classes: int | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Flip 30% of labels randomly on 40% of clients (FedNoisy / S7)."""
    if cid >= max(1, int(round(0.4 * K))):
        return imgs, labels
    rng = np.random.default_rng(seed + cid * 53)
    mod = labels.copy()
    n_flip = int(round(0.30 * len(mod)))
    if n_flip > 0:
        inferred_cls = 100 if (len(mod) > 0 and int(np.max(mod)) >= 10) else 10
        n_cls = int(num_classes) if num_classes is not None else max(get_active_num_classes(), inferred_cls)
        flip_idx = rng.choice(len(mod), size=n_flip, replace=False)
        for i in flip_idx:
            old = int(mod[i])
            new = int(rng.integers(0, n_cls - 1))
            mod[i] = new if new < old else new + 1
    return imgs, mod


TRANSFORM_LIST: list[tuple[str, TransformFn]] = [
    ("identity", tf_identity),
    ("gaussian_noise_graded", tf_gaussian_noise_graded),
    ("rotation_clusters", tf_rotation_clusters),
    ("brightness_contrast_shift", tf_brightness_contrast_shift),
    ("heterogeneous_label_noise", tf_heterogeneous_label_noise),
]
TRANSFORM_REGISTRY: dict[str, TransformFn] = dict(TRANSFORM_LIST)
