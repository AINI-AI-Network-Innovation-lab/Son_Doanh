"""Fixed constant seed policy (static baseline)."""

from __future__ import annotations

from common.BaseSeedPolicy import BaseSeedPolicy


class FixedSeedPolicy(BaseSeedPolicy):
    """Keep ``data_seed`` constant across all rounds."""

    def __init__(self, fixed_seed: int = 1) -> None:
        self.fixed_seed = int(fixed_seed)

    def __call__(self, server_round: int, current_seed: int) -> int:
        del server_round, current_seed
        return self.fixed_seed
