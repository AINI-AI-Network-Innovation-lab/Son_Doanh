"""Shared type contracts and post-step validators for per-round dynamic FL data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import torch

PartitionFn = Callable[
    [np.ndarray, Optional[np.ndarray], int, int, dict[str, Any]],
    dict[int, np.ndarray],
]
TransformFn = Callable[
    [torch.Tensor, np.ndarray, int, int, int],
    tuple[torch.Tensor, np.ndarray],
]


@dataclass(frozen=True)
class ClientRawSplit:
    """Unified intermediate payload passed from Step 1 (Partition) to Step 2 (Transform)."""

    images_0_1: torch.Tensor
    labels: np.ndarray
    partition_id: int
    num_partitions: int
    round_seed: int


def validate_partition_output(
    parts: dict[int, np.ndarray], num_partitions: int, n_total: int, name: str
) -> dict[int, np.ndarray]:
    """Validate Step 1 output: `{cid: 1D int64 index array}` covering all `0..K-1`."""
    if not isinstance(parts, dict):
        raise TypeError(
            f"Partitioner '{name}' must return dict[int, np.ndarray], got {type(parts)}"
        )
    validated: dict[int, np.ndarray] = {}
    for cid in range(num_partitions):
        if cid not in parts:
            raise KeyError(f"Partitioner '{name}' missing client key {cid}")
        arr = np.asarray(parts[cid], dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(
                f"Partitioner '{name}' client {cid} indices must be 1D, got shape {arr.shape}"
            )
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= n_total):
            raise ValueError(
                f"Partitioner '{name}' client {cid} has out-of-range sample indices"
            )
        validated[cid] = arr
    return validated


def validate_transform_output(
    imgs: torch.Tensor, labels: np.ndarray, expected_shape: tuple[int, ...], name: str
) -> tuple[torch.Tensor, np.ndarray]:
    """Validate Step 2 output: `(float32 Tensor[N,3,H,W] in [0,1], int64[N])`."""
    if not isinstance(imgs, torch.Tensor) or imgs.dtype != torch.float32:
        raise TypeError(f"Transform '{name}' must return float32 torch.Tensor images")
    if tuple(imgs.shape) != expected_shape:
        raise ValueError(
            f"Transform '{name}' changed image shape from {expected_shape} to {tuple(imgs.shape)}"
        )
    if not torch.isfinite(imgs).all():
        raise ValueError(f"Transform '{name}' produced non-finite pixel values")
    lbl_arr = np.asarray(labels, dtype=np.int64)
    if lbl_arr.ndim != 1 or int(lbl_arr.shape[0]) != int(imgs.shape[0]):
        raise ValueError(
            f"Transform '{name}' returned mismatched labels shape {lbl_arr.shape} vs {imgs.shape[0]}"
        )
    return imgs, lbl_arr
