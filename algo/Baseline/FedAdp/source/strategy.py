"""Flower Server strategy for FedAdp inheriting from ``StatefulGlobalStrategy`` (``MyCustomStrategy``)."""

from collections.abc import Iterable
import math

import torch
from flwr.app import ArrayRecord, Message, MetricRecord

from common.strategy import MyCustomStrategy


class FedAdp(MyCustomStrategy):
    """FedAdp strategy weighting client updates via smoothed gradient-angle Gompertz scores."""

    def __init__(
        self,
        decrease_speed: float | None = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.decrease_speed = float(decrease_speed) if decrease_speed is not None else 1.0
        self.smooth_angles: dict[int | str, float] = {}
        self.client_rounds: dict[int | str, int] = {}
        self.logits: dict[int | str, float] = {}

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Aggregate client deltas weighted by softmax of Gompertz scores on smoothed gradient angles."""
        del server_round
        valid_replies = self.filter_valid_replies(replies)
        if not valid_replies or self.current_global_sd is None:
            return None, None

        client_data = []
        n_total = 0

        for msg in valid_replies:
            metrics = msg.content["metrics"]
            lr = float(metrics["lr"])
            train_loss = float(metrics["train_loss"])
            num_examples = int(metrics.get("num-examples", metrics.get("num_examples", 1)))
            delta_w = msg.content["arrays"].to_torch_state_dict()

            delta_vec = torch.cat([v.float().reshape(-1) for v in delta_w.values()])
            grad_vec = -delta_vec / max(lr, 1e-12)
            n_total += num_examples

            client_data.append(
                {
                    "id": msg.metadata.src_node_id,
                    "delta_vec": delta_vec,
                    "num_examples": num_examples,
                    "train_loss": train_loss,
                    "grad_vec": grad_vec,
                    "delta_w": delta_w,
                }
            )

        grad_vec_global = torch.zeros_like(client_data[0]["grad_vec"])
        for client in client_data:
            grad_vec_global += (client["num_examples"] / max(1, n_total)) * client["grad_vec"]

        for client in client_data:
            cid = client["id"]
            grad_vec = client["grad_vec"]
            dot_prod = torch.dot(grad_vec, grad_vec_global)
            norm_local = torch.norm(grad_vec)
            norm_global = torch.norm(grad_vec_global)
            cos_val = torch.clamp(dot_prod / (norm_local * norm_global + 1e-8), -1.0, 1.0)
            angle = torch.acos(cos_val).item()

            self.client_rounds[cid] = self.client_rounds.get(cid, 0) + 1
            c_i = self.client_rounds[cid]
            if cid not in self.smooth_angles:
                self.smooth_angles[cid] = angle
            else:
                self.smooth_angles[cid] = (
                    self.smooth_angles[cid] * (c_i - 1) + angle
                ) / c_i

            theta_smooth = self.smooth_angles[cid]
            alpha = self.decrease_speed
            inner_exp = math.exp(-alpha * (theta_smooth - 1.0))
            score_f = alpha * (1.0 - math.exp(-inner_exp))

            self.logits[cid] = score_f
            client["score_f"] = score_f

        max_score = max(client["score_f"] for client in client_data)
        exps = [math.exp(client["score_f"] - max_score) for client in client_data]
        total_exp = sum(exps)
        softmax_weights = [e / total_exp for e in exps]

        new_w = {k: v.clone() for k, v in self.current_global_sd.items()}
        for client, p_k in zip(client_data, softmax_weights):
            delta_dict = client["delta_w"]
            for key in new_w:
                if new_w[key].is_floating_point():
                    new_w[key] = (
                        new_w[key].float() + p_k * delta_dict[key].float()
                    ).to(new_w[key].dtype)

        avg_loss = sum(
            client["train_loss"] * (client["num_examples"] / max(1, n_total))
            for client in client_data
        )
        arrays = ArrayRecord(new_w)
        self._cache_arrays(arrays)
        return arrays, MetricRecord({"train_loss": float(avg_loss)})
