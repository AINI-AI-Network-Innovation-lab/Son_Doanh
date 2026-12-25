"""No-op identity transform (clean data)."""

from __future__ import annotations

from typing import Any

import torch

from common.BaseTransform import BaseTransform


class IdentityTransform(BaseTransform):
    """No-op identity transform (default clean data)."""

    def __call__(
        self,
        batch: dict[str, Any],
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del generator, kwargs
        return batch
