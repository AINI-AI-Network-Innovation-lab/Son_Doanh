"""Every-round seed update policy (maximum drift)."""

from __future__ import annotations

from common.BaseSeedPolicy import BaseSeedPolicy


class EveryRoundPolicy(BaseSeedPolicy):
    """Change ``data_seed`` on every single communication round."""

    def __call__(self, server_round: int, current_seed: int) -> int:
        del current_seed
        return int(server_round)
