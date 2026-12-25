"""Flower Server strategy for FedNova + SCAFFOLD (Son) inheriting ``StatefulGlobalStrategy`` (``MyCustomStrategy``)."""

from collections.abc import Iterable
from typing import Optional

import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy import MyCustomStrategy


class FedNovaScaffold(MyCustomStrategy):
    """Strategy combining FedNova normalized averaging with SCAFFOLD control variates."""

    def __init__(
        self,
        num_total_clients: int = 10,
        efficient_step_length: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.num_total_clients = int(num_total_clients)
        self.efficient_step_length = efficient_step_length
        self.c_global: Optional[dict[str, torch.Tensor]] = None

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Cache global weights, inject ``data_seed`` via super(), and attach ``control_variate``."""
        messages = list(super().configure_train(server_round, arrays, config, grid))
        if self.c_global is None:
            w_dict = arrays.to_torch_state_dict()
            self.c_global = {k: torch.zeros_like(v) for k, v in w_dict.items()}
        c_record = ArrayRecord(self.c_global)
        for msg in messages:
            msg.content["control_variate"] = c_record
        return messages

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Update global model via FedNova and global control variate ``c_global`` via SCAFFOLD."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies or self.current_global_sd is None or self.c_global is None:
            return None, None

        client_data = []
        n_total = 0
        for msg in valid_replies:
            metrics = msg.content["metrics"]
            n_k = int(metrics["num-examples"])
            a_k = float(metrics["a_k"])
            train_loss = float(metrics.get("train_loss", 0.0))
            d_k = msg.content["arrays"].to_torch_state_dict()
            delta_c_k = msg.content["control_variate"].to_torch_state_dict()
            client_data.append(
                {
                    "n_k": n_k,
                    "a_k": a_k,
                    "d_k": d_k,
                    "delta_c_k": delta_c_k,
                    "train_loss": train_loss,
                }
            )
            n_total += n_k

        sample_dict = client_data[0]["d_k"]
        d_global = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in sample_dict.items()}
        sum_delta_c = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in sample_dict.items()}
        tau_eff_auto = 0.0
        weighted_loss = 0.0

        for client in client_data:
            p_k = client["n_k"] / max(1, n_total)
            tau_eff_auto += p_k * client["a_k"]
            weighted_loss += p_k * client["train_loss"]
            for k in d_global:
                if d_global[k].is_floating_point():
                    d_global[k] += p_k * client["d_k"][k].float()
            for k in sum_delta_c:
                if sum_delta_c[k].is_floating_point():
                    sum_delta_c[k] += client["delta_c_k"][k].float()

        tau_eff = (
            float(self.efficient_step_length)
            if self.efficient_step_length is not None
            else tau_eff_auto
        )

        w_next = {}
        for k, cur_t in self.current_global_sd.items():
            if cur_t.is_floating_point():
                w_next[k] = (cur_t.float() + tau_eff * d_global[k]).to(cur_t.dtype)
            else:
                w_next[k] = cur_t.clone()

        for k in self.c_global:
            if self.c_global[k].is_floating_point():
                self.c_global[k] = (
                    self.c_global[k].float()
                    + sum_delta_c[k] / max(1, self.num_total_clients)
                ).to(self.c_global[k].dtype)

        new_arrays = ArrayRecord(w_next)
        self._cache_arrays(new_arrays)
        return new_arrays, MetricRecord(
            {"train_loss": float(weighted_loss), "tau_eff": float(tau_eff)}
        )
