"""Abstract base class for server-side ``data_seed`` update policies."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseSeedPolicy(ABC):
    """Defines when and how ``data_seed`` changes across FL communication rounds."""

    @abstractmethod
    def __call__(self, server_round: int, current_seed: int) -> int:
        """Return the ``data_seed`` to broadcast for ``server_round``."""
        pass
