"""Milestone regime-shift seed update policy."""

from __future__ import annotations

from common.BaseSeedPolicy import BaseSeedPolicy


class MilestonePolicy(BaseSeedPolicy):
    """Change ``data_seed`` only at predefined milestone rounds."""

    def __init__(self, milestones: tuple[int, ...] = (1, 5, 10, 15, 20)) -> None:
        self.milestones = set(int(r) for r in milestones)

    def __call__(self, server_round: int, current_seed: int) -> int:
        if server_round == 1 or server_round in self.milestones:
            return server_round
        return current_seed
