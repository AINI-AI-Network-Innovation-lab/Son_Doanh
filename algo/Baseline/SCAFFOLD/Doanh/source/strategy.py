"""Flower Server strategy for SCAFFOLD + FedEntropy (Doanh) inheriting ``StatefulGlobalStrategy`` (``MyCustomStrategy``)."""

from collections.abc import Iterable
from typing import Optional

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from common.strategy import MyCustomStrategy


class ScaffoldFedEntropy(MyCustomStrategy):
    """Strategy combining SCAFFOLD control variates with FedEntropy MEJ filtering/weighting."""

    def __init__(
        self,
        initial_server_c: Optional[ArrayRecord] = None,
        server_lr: float = 1.0,
        entropy_gamma: float = 1.0,
        use_mej_filter: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.server_c = initial_server_c
        self.server_lr = float(server_lr)
        self.entropy_gamma = float(entropy_gamma)
        self.use_mej_filter = bool(use_mej_filter)

    @staticmethod
    def _shannon_entropy(dist: np.ndarray, eps: float = 1e-12) -> float:
        clipped = np.clip(dist, eps, 1.0)
        return float(-np.sum(clipped * np.log(clipped)))

    def _maximum_entropy_judgment(
        self, soft_labels: list[np.ndarray], num_examples: list[int]
    ) -> list[int]:
        """Maximum Entropy Judgment (MEJ) client subset selection."""
        active_indices = list(range(len(soft_labels)))
        if not self.use_mej_filter or len(active_indices) <= 2:
            return active_indices

        def group_entropy(indices: list[int]) -> float:
            total_n = max(1, sum(num_examples[i] for i in indices))
            agg_dist = sum(num_examples[i] * soft_labels[i] for i in indices) / total_n
            return self._shannon_entropy(agg_dist)

        while len(active_indices) > 2:
            current_ent = group_entropy(active_indices)
            best_ent = current_ent
            worst_idx = None
            for idx in active_indices:
                candidate = [i for i in active_indices if i != idx]
                cand_ent = group_entropy(candidate)
                if cand_ent > best_ent:
                    best_ent = cand_ent
                    worst_idx = idx
            if worst_idx is not None:
                active_indices.remove(worst_idx)
            else:
                break

        return active_indices

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Cache global weights, inject ``data_seed`` via super(), and attach ``server_c``."""
        if self.server_c is None:
            w_dict = arrays.to_torch_state_dict()
            self.server_c = ArrayRecord(
                {k: torch.zeros_like(v) for k, v in w_dict.items() if v.is_floating_point()}
            )
        messages = list(super().configure_train(server_round, arrays, config, grid))
        for msg in messages:
            msg.content["server_c"] = self.server_c
        return messages

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """Filter clients via FedEntropy MEJ and update global weights + control variate ``c``."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies or self.current_global_sd is None or self.server_c is None:
            return None, None

        num_received = len(valid_replies)
        num_examples_list = []
        soft_labels_list = []
        local_entropies = []
        state_dicts = []
        delta_c_dicts = []

        for msg in valid_replies:
            metrics = msg.content["metrics"]
            num_examples_list.append(int(metrics["num-examples"]))
            soft_labels_list.append(np.array(metrics["soft_labels"], dtype=np.float64))
            local_entropies.append(float(metrics["local_entropy"]))
            state_dicts.append(msg.content["arrays"].to_torch_state_dict())
            delta_c_dicts.append(msg.content["delta_c"].to_torch_state_dict())

        selected_indices = self._maximum_entropy_judgment(
            soft_labels_list, num_examples_list
        )

        raw_weights = [
            num_examples_list[idx] * (max(local_entropies[idx], 1e-6) ** self.entropy_gamma)
            for idx in selected_indices
        ]
        norm_weights = self.normalize_weights(raw_weights, len(selected_indices))

        new_global_state_dict = {}
        server_c_dict = self.server_c.to_torch_state_dict()

        for key, ref_tensor in state_dicts[0].items():
            if not ref_tensor.is_floating_point():
                new_global_state_dict[key] = state_dicts[selected_indices[0]][key].clone()
            elif key not in server_c_dict:
                agg_buffer = torch.zeros_like(ref_tensor, dtype=torch.float32)
                for w, idx in zip(norm_weights, selected_indices):
                    agg_buffer += w * state_dicts[idx][key].float()
                new_global_state_dict[key] = agg_buffer.to(ref_tensor.dtype)
            else:
                x_old = self.current_global_sd[key].float()
                delta_y = torch.zeros_like(x_old, dtype=torch.float32)
                for w, idx in zip(norm_weights, selected_indices):
                    delta_y += w * (state_dicts[idx][key].float() - x_old)
                new_global_state_dict[key] = (x_old + self.server_lr * delta_y).to(
                    ref_tensor.dtype
                )

        inv_n = 1.0 / max(num_received, 1)
        for key in server_c_dict:
            sum_delta_c = torch.zeros_like(server_c_dict[key], dtype=torch.float32)
            for idx in selected_indices:
                if key in delta_c_dicts[idx]:
                    sum_delta_c += delta_c_dicts[idx][key].float()
            server_c_dict[key] = (
                server_c_dict[key].float() + inv_n * sum_delta_c
            ).to(server_c_dict[key].dtype)

        self.server_c = ArrayRecord(server_c_dict)

        avg_loss = sum(
            w * float(valid_replies[idx].content["metrics"]["train_loss"])
            for w, idx in zip(norm_weights, selected_indices)
        )
        agg_soft_dist = sum(
            w * soft_labels_list[idx] for w, idx in zip(norm_weights, selected_indices)
        )
        group_ent = self._shannon_entropy(agg_soft_dist)

        new_arrays = ArrayRecord(new_global_state_dict)
        self._cache_arrays(new_arrays)
        return new_arrays, MetricRecord(
            {
                "train_loss": float(avg_loss),
                "selected_clients": len(selected_indices),
                "group_entropy": float(group_ent),
            }
        )
