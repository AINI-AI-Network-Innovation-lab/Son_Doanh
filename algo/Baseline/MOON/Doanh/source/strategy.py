"""Flower Server strategy for MOON + FedDisco (Doanh) inheriting ``WeightedFedAvg`` (``MyCustomStrategy``)."""

from collections.abc import Iterable
from typing import Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy import MyCustomStrategy


class FedDisco(MyCustomStrategy):
    """FedDisco discrepancy-aware aggregation combined with MOON client config."""

    def __init__(
        self,
        moon_mu: float = 1.0,
        temperature: float = 0.5,
        disco_a: float = 0.5,
        disco_b: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.moon_mu = float(moon_mu)
        self.temperature = float(temperature)
        self.disco_a = float(disco_a)
        self.disco_b = float(disco_b)

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Inject MOON hyperparameters into round config and delegate to ``MyCustomStrategy``."""
        round_config = (
            ConfigRecord(dict(config)) if config is not None else ConfigRecord()
        )
        round_config["moon-mu"] = self.moon_mu
        round_config["temperature"] = self.temperature
        return super().configure_train(server_round, arrays, round_config, grid)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate client updates using FedDisco weights: ReLU(n_k / N - a * d_k + b)."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies:
            return None, None

        num_examples_list = [
            int(msg.content["metrics"]["num-examples"]) for msg in valid_replies
        ]
        discrepancies = [
            float(msg.content["metrics"].get("discrepancy", 0.0))
            for msg in valid_replies
        ]
        total_examples = max(1, sum(num_examples_list))

        raw_weights = [
            max(0.0, (n_k / total_examples) - self.disco_a * d_k + self.disco_b)
            for n_k, d_k in zip(num_examples_list, discrepancies)
        ]
        if sum(raw_weights) <= 0.0:
            raw_weights = [float(n_k) for n_k in num_examples_list]

        return self.aggregate_weighted_replies(valid_replies, raw_weights)
