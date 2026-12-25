"""Random probability seed update policy."""

from __future__ import annotations

import random

from common.BaseSeedPolicy import BaseSeedPolicy


class RandomPolicy(BaseSeedPolicy):
    """Change ``data_seed`` independently each round with probability ``prob``."""

    def __init__(self, prob: float = 0.3, rng_seed: int | None = None) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ValueError("prob phai nam trong doan [0.0, 1.0]")
        self.prob = float(prob)
        self.server_rng = random.Random(rng_seed)

    def __call__(self, server_round: int, current_seed: int) -> int:
        if server_round == 1 or self.server_rng.random() < self.prob:
            return server_round
        return current_seed
