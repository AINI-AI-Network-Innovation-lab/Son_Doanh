"""Cluster-wise 90-degree image rotation transform."""

from __future__ import annotations

from typing import Any

import torch

from common.BaseTransform import BaseTransform


class RotationClustersTransform(BaseTransform):
    """Rotate images by 0/90/180/270 degrees based on ``partition_id % 4``."""

    def __init__(self, default_k: int = 1) -> None:
        self.default_k = int(default_k) % 4

    def __call__(
        self,
        batch: dict[str, Any],
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del generator
        partition_id = kwargs.get("partition_id")
        rot_k = int(partition_id) % 4 if partition_id is not None else self.default_k
        if rot_k == 0:
            return batch

        imgs = batch["img"]
        if isinstance(imgs, torch.Tensor):
            dims = [2, 3] if imgs.ndim == 4 else [1, 2]
            batch["img"] = torch.rot90(imgs, k=rot_k, dims=dims).contiguous()
        else:
            batch["img"] = [
                torch.rot90(img, k=rot_k, dims=[1, 2]).contiguous() for img in imgs
            ]
        return batch
