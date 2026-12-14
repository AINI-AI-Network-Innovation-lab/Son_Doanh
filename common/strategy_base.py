"""Base Flower strategy helpers for weighted and stateful server-side aggregation."""

from typing import Iterable, Optional, Sequence

import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from common.training import weighted_state_dict_average


class WeightedFedAvg(FedAvg):
    """Base strategy extending ``FedAvg`` with reusable weighted aggregation helpers."""

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Inject ``server-round`` into ``config`` before dispatching TRAIN messages."""
        config["server-round"] = server_round
        return super().configure_train(server_round, arrays, config, grid)

    def configure_evaluate(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Inject ``server-round`` into ``config`` before dispatching EVALUATE messages."""
        config["server-round"] = server_round
        return super().configure_evaluate(server_round, arrays, config, grid)

    @staticmethod
    def filter_valid_replies(replies: Iterable[Message]) -> list[Message]:
        """Return only non-error client reply messages that contain payloads."""
        return [msg for msg in replies if msg.has_content() and not msg.has_error()]

    @staticmethod
    def normalize_weights(weights: Sequence[float], count: int) -> list[float]:
        """Normalize non-negative weights to sum to 1, falling back to uniform."""
        if count <= 0:
            return []
        total_w = float(sum(weights))
        if total_w <= 0.0:
            return [1.0 / count] * count
        return [float(w) / total_w for w in weights]

    def weighted_train_loss(
        self,
        valid_replies: list[Message],
        weights: Optional[Sequence[float]] = None,
        loss_key: str = "train_loss",
    ) -> float:
        """Compute weighted average of ``loss_key`` across ``valid_replies``."""
        if not valid_replies:
            return 0.0
        if weights is None:
            raw = [
                float(msg.content["metrics"].get(self.weighted_by_key, 1.0))
                for msg in valid_replies
            ]
        else:
            raw = list(weights)
        norm_w = self.normalize_weights(raw, len(valid_replies))
        return sum(
            w * float(msg.content["metrics"].get(loss_key, 0.0))
            for w, msg in zip(norm_w, valid_replies)
        )

    def _build_train_messages(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        node_ids: list[int],
    ) -> Iterable[Message]:
        """Inject server round into ``config`` and construct TRAIN messages."""
        config["server-round"] = server_round
        record = RecordDict(
            {self.arrayrecord_key: arrays, self.configrecord_key: config}
        )
        return self._construct_messages(record, node_ids, MessageType.TRAIN)

    @staticmethod
    def aggregate_weighted_replies(
        valid_replies: list[Message],
        weights: list[float],
        loss_key: str = "train_loss",
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate client state dicts and weighted training loss using ``weights``."""
        if not valid_replies:
            return None, None
        norm_weights = WeightedFedAvg.normalize_weights(weights, len(valid_replies))
        state_dicts = [
            msg.content["arrays"].to_torch_state_dict() for msg in valid_replies
        ]
        agg_sd = weighted_state_dict_average(state_dicts, norm_weights)

        avg_loss = sum(
            w * float(msg.content["metrics"][loss_key])
            for w, msg in zip(norm_weights, valid_replies)
            if loss_key in msg.content["metrics"]
        )
        return ArrayRecord(agg_sd), MetricRecord({loss_key: float(avg_loss)})


class StatefulGlobalStrategy(WeightedFedAvg):
    """Base strategy that caches the current round's global ``state_dict`` on CPU."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.current_global_sd: Optional[dict[str, torch.Tensor]] = None

    @staticmethod
    def _clone_state_dict(
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    def _cache_arrays(self, arrays: Optional[ArrayRecord]) -> None:
        if arrays is not None:
            self.current_global_sd = self._clone_state_dict(arrays.to_torch_state_dict())

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Cache broadcast global parameters before dispatching client training."""
        self._cache_arrays(arrays)
        return super().configure_train(server_round, arrays, config, grid)
