"""Base Flower strategy helpers for weighted server-side aggregation."""

from typing import Iterable, Optional

from flwr.app import ArrayRecord, Message, MetricRecord
from flwr.serverapp.strategy import FedAvg

from common.training import weighted_state_dict_average


class WeightedFedAvg(FedAvg):
    """Base strategy extending ``FedAvg`` with reusable weighted aggregation helpers."""

    @staticmethod
    def filter_valid_replies(replies: Iterable[Message]) -> list[Message]:
        """Return only non-error client reply messages that contain payloads."""
        return [msg for msg in replies if msg.has_content() and not msg.has_error()]

    @staticmethod
    def aggregate_weighted_replies(
        valid_replies: list[Message],
        weights: list[float],
        loss_key: str = "train_loss",
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate client state dicts and weighted training loss using ``weights``."""
        if not valid_replies:
            return None, None
        total_w = float(sum(weights))
        norm_weights = (
            [1.0 / len(valid_replies)] * len(valid_replies)
            if total_w <= 0.0
            else [float(w) / total_w for w in weights]
        )
        state_dicts = [msg.content["arrays"].to_torch_state_dict() for msg in valid_replies]
        agg_sd = weighted_state_dict_average(state_dicts, norm_weights)

        avg_loss = 0.0
        for w, msg in zip(norm_weights, valid_replies):
            metrics = msg.content["metrics"]
            if loss_key in metrics:
                avg_loss += w * float(metrics[loss_key])

        return ArrayRecord(agg_sd), MetricRecord({loss_key: float(avg_loss)})
