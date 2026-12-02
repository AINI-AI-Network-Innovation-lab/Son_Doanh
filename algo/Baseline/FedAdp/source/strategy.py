from collections.abc import Iterable
import math
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg


class FedAdp(FedAvg):
    """FedAdp strategy weighting client updates via smoothed gradient-angle Gompertz scores."""

    def __init__(
        self,
        decrease_speed: float | None = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.decrease_speed = decrease_speed if decrease_speed is not None else 1.0
        self.current_arrays: ArrayRecord | None = None
        self.smooth_angles: dict[int | str, float] = {}
        self.client_rounds: dict[int | str, int] = {}
        self.logits: dict[int | str, float] = {}

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Cache global model and delegate message construction to FedAvg."""
        self.current_arrays = arrays
        return list(super().configure_train(server_round, arrays, config, grid))

    def aggregate_train(self, server_round: int, replies: Iterable[Message]):
        """Aggregate client deltas weighted by softmax of Gompertz scores on smoothed gradient angles."""
        valid_replies = [msg for msg in replies if msg.has_content()]
        if not valid_replies or self.current_arrays is None:
            return None, None

        client_data = []
        n_total = 0

        for msg in valid_replies:
            metrics = msg.content["metrics"]
            lr = metrics["lr"]
            train_loss = metrics["train_loss"]
            num_examples = metrics["num_examples"]
            delta_w = msg.content["arrays"].to_torch_state_dict()

            delta_vec = torch.cat([v.view(-1) for v in delta_w.values()])
            grad_vec = -delta_vec / lr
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
            grad_vec_global += (client["num_examples"] / n_total) * client["grad_vec"]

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

        total_exp = sum(math.exp(client["score_f"]) for client in client_data)
        softmax_logits = {
            client["id"]: math.exp(client["score_f"]) / total_exp for client in client_data
        }

        current_w = self.current_arrays.to_torch_state_dict()
        new_w = {k: v.clone() for k, v in current_w.items()}
        for client in client_data:
            p_k = softmax_logits[client["id"]]
            delta_dict = client["delta_w"]
            for key in new_w:
                new_w[key] += p_k * delta_dict[key]

        avg_loss = sum(
            client["train_loss"] * (client["num_examples"] / n_total) for client in client_data
        )
        return ArrayRecord(new_w), MetricRecord({"train_loss": float(avg_loss)})
