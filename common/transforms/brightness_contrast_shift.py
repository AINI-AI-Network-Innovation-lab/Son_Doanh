"""Client-specific brightness and contrast shift transform."""

from __future__ import annotations

from typing import Any

import torch

from common.BaseTransform import BaseTransform


class BrightnessContrastShiftTransform(BaseTransform):
    """Apply client-specific contrast and brightness covariate shift."""

    def __init__(self, contrast: float = 1.15, brightness: float = 0.08) -> None:
        self.contrast = float(contrast)
        self.brightness = float(brightness)

    def __call__(
        self,
        batch: dict[str, Any],
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del generator
        partition_id = kwargs.get("partition_id")
        num_partitions = kwargs.get("num_partitions")
        if partition_id is not None and num_partitions is not None:
            frac = (int(partition_id) / max(1, int(num_partitions) - 1)) - 0.5
            contrast = 1.0 + 0.5 * frac
            brightness = 0.25 * frac
        else:
            contrast = self.contrast
            brightness = self.brightness

        imgs = batch["img"]
        if isinstance(imgs, torch.Tensor):
            batch["img"] = imgs * contrast + brightness
        else:
            batch["img"] = [img * contrast + brightness for img in imgs]
        return batch
