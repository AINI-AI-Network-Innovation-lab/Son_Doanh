"""Burst-drift seed update policy."""

from __future__ import annotations

from common.BaseSeedPolicy import BaseSeedPolicy


class BurstDriftPolicy(BaseSeedPolicy):
    """Alternate between ``stable_len`` static rounds and ``burst_len`` drift rounds."""

    def __init__(self, stable_len: int = 4, burst_len: int = 2) -> None:
        if stable_len <= 0 or burst_len <= 0:
            raise ValueError("stable_len va burst_len phai lon hon 0")
        self.stable_len = int(stable_len)
        self.burst_len = int(burst_len)

    def __call__(self, server_round: int, current_seed: int) -> int:
        if server_round == 1:
            return server_round
        cycle = self.stable_len + self.burst_len
        pos = (server_round - 1) % cycle
        if pos >= self.stable_len:
            return server_round
        return current_seed
