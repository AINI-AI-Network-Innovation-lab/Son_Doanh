"""Additive Gaussian noise transform (graded by client id when provided)."""

from __future__ import annotations

from typing import Any

import torch

from common.BaseTransform import BaseTransform


class GaussianNoiseTransform(BaseTransform):
    """Additive Gaussian noise (graded by ``partition_id`` when provided, else fixed ``std``)."""

    def __init__(self, std: float = 0.1, max_std: float = 0.16) -> None:
        self.std = float(std)
        self.max_std = float(max_std)

    def __call__(
        self,
        batch: dict[str, Any],
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        partition_id = kwargs.get("partition_id")
        num_partitions = kwargs.get("num_partitions")
        if partition_id is not None and num_partitions is not None:
            sigma = self.max_std * ((int(partition_id) + 1) / max(1, int(num_partitions)))
        else:
            sigma = self.std

        imgs = batch["img"]
        if isinstance(imgs, torch.Tensor):
            noise = torch.randn(
                imgs.shape, generator=generator, dtype=imgs.dtype, device=imgs.device
            ) * sigma
            batch["img"] = imgs + noise
        else:
            batch["img"] = [
                img
                + torch.randn(
                    img.shape, generator=generator, dtype=img.dtype, device=img.device
                )
                * sigma
                for img in imgs
            ]
        return batch
