"""Periodic seed update policy."""

from __future__ import annotations

from common.BaseSeedPolicy import BaseSeedPolicy


class PeriodicPolicy(BaseSeedPolicy):
    """Change ``data_seed`` periodically every ``period`` rounds."""

    def __init__(self, period: int = 5) -> None:
        if period <= 0:
            raise ValueError("period phai lon hon 0")
        self.period = int(period)

    def __call__(self, server_round: int, current_seed: int) -> int:
        if server_round == 1 or (server_round - 1) % self.period == 0:
            return server_round
        return current_seed
