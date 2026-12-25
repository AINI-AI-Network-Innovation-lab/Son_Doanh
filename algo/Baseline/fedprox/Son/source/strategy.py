"""Flower Server strategy for FedProx inheriting from ``MyCustomStrategy``."""

from collections.abc import Iterable

from flwr.app import ArrayRecord, ConfigRecord, Message
from flwr.serverapp import Grid

from common.strategy import MyCustomStrategy


class FedProxStrategy(MyCustomStrategy):
    """FedProx strategy broadcasting ``proximal-mu`` alongside dynamic ``data_seed``."""

    def __init__(self, proximal_mu: float = 0.01, **kwargs) -> None:
        super().__init__(**kwargs)
        self.proximal_mu = float(proximal_mu)

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Inject ``proximal-mu`` into round config and delegate to ``MyCustomStrategy``."""
        round_config = (
            ConfigRecord(dict(config)) if config is not None else ConfigRecord()
        )
        round_config["proximal-mu"] = self.proximal_mu
        return super().configure_train(server_round, arrays, round_config, grid)
