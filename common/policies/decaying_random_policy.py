"""Decaying-probability random seed update policy."""

from __future__ import annotations

import random

from common.BaseSeedPolicy import BaseSeedPolicy


class DecayingRandomPolicy(BaseSeedPolicy):
    """Change ``data_seed`` with exponentially decaying probability."""

    def __init__(
        self,
        init_prob: float = 0.5,
        decay: float = 0.9,
        min_prob: float = 0.05,
        rng_seed: int | None = None,
    ) -> None:
        if not 0.0 <= min_prob <= init_prob <= 1.0:
            raise ValueError("0.0 <= min_prob <= init_prob <= 1.0 required")
        self.init_prob = float(init_prob)
        self.decay = float(decay)
        self.min_prob = float(min_prob)
        self.server_rng = random.Random(rng_seed)

    def __call__(self, server_round: int, current_seed: int) -> int:
        if server_round == 1:
            return server_round
        prob = max(self.min_prob, self.init_prob * (self.decay ** (server_round - 1)))
        if self.server_rng.random() < prob:
            return server_round
        return current_seed
