"""Flower Server strategy for FedNova + MOON (Son) inheriting ``StatefulGlobalStrategy`` (``MyCustomStrategy``)."""

from collections.abc import Iterable
from typing import Optional

import torch
from flwr.app import ArrayRecord, Message, MetricRecord

from common.strategy import MyCustomStrategy


class FedNovaMOON(MyCustomStrategy):
    """FedNova normalized averaging strategy for MOON clients."""

    def __init__(
        self,
        num_total_clients: int = 10,
        efficient_step_length: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.num_total_clients = int(num_total_clients)
        self.efficient_step_length = efficient_step_length

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Aggregate normalized client updates ``d_k`` scaled by ``tau_eff`` (FedNova)."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies or self.current_global_sd is None:
            return None, None

        client_data = []
        n_total = 0
        for msg in valid_replies:
            metrics = msg.content["metrics"]
            n_k = int(metrics["num-examples"])
            a_k = float(metrics["a_k"])
            train_loss = float(metrics["train_loss"])
            d_k = msg.content["arrays"].to_torch_state_dict()
            n_total += n_k
            client_data.append({"n_k": n_k, "a_k": a_k, "d_k": d_k, "train_loss": train_loss})

        sample_dict = client_data[0]["d_k"]
        d_global = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in sample_dict.items()}
        tau_eff_auto = 0.0
        weighted_loss = 0.0

        for client in client_data:
            p_k = client["n_k"] / max(1, n_total)
            tau_eff_auto += p_k * client["a_k"]
            weighted_loss += p_k * client["train_loss"]
            for key, tensor in client["d_k"].items():
                if d_global[key].is_floating_point():
                    d_global[key] += p_k * tensor.float()

        tau_eff = (
            float(self.efficient_step_length)
            if self.efficient_step_length is not None
            else tau_eff_auto
        )

        w_next = {}
        for key, cur_t in self.current_global_sd.items():
            if cur_t.is_floating_point():
                w_next[key] = (cur_t.float() + tau_eff * d_global[key]).to(cur_t.dtype)
            else:
                w_next[key] = cur_t.clone()

        new_arrays = ArrayRecord(w_next)
        self._cache_arrays(new_arrays)
        return new_arrays, MetricRecord(
            {"train_loss": float(weighted_loss), "tau_eff": float(tau_eff)}
        )
