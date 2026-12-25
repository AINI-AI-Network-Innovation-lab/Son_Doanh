"""Random-interval seed update policy."""

from __future__ import annotations

import random

from common.BaseSeedPolicy import BaseSeedPolicy


class RandomIntervalPolicy(BaseSeedPolicy):
    """Hold ``data_seed`` for a random interval in ``[min_gap, max_gap]`` rounds."""

    def __init__(
        self, min_gap: int = 2, max_gap: int = 6, rng_seed: int | None = None
    ) -> None:
        if min_gap <= 0 or max_gap < min_gap:
            raise ValueError("min_gap phai > 0 va max_gap >= min_gap")
        self.min_gap = int(min_gap)
        self.max_gap = int(max_gap)
        self.server_rng = random.Random(rng_seed)
        self._next_change_round = 1

    def __call__(self, server_round: int, current_seed: int) -> int:
        if server_round == 1 or server_round >= self._next_change_round:
            gap = self.server_rng.randint(self.min_gap, self.max_gap)
            self._next_change_round = server_round + gap
            return server_round
        return current_seed
