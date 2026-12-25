"""Abstract base class for client-level batch data transforms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseTransform(ABC):
    """Base interface for post-partition client data transforms."""

    @abstractmethod
    def __call__(
        self,
        batch: dict[str, Any],
        generator: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Transform a batch dict containing ``'img'`` (and optionally ``'label'``)."""
        pass
