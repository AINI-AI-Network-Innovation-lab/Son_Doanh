"""Base Flower strategy ``MyCustomStrategy`` managing ``data_seed`` via ``SEED_POLICIES``."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Optional

import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from common.seed_policies import SEED_POLICIES

# Dinh nghia kieu ham Policy thay doi seed: (server_round, current_seed) -> next_seed
SeedPolicy = Callable[[int, int], int]


class MyCustomStrategy(FedAvg):
    """Base strategy quan ly ``data_seed`` dong theo policy tu ``SEED_POLICIES``.

    Neu khong truyen ``seed_policy`` khi khoi tao, strategy tu dong chon ngau nhien
    1 policy trong ``SEED_POLICIES`` va ap dung xuyen suot tu vong 1 den cuoi.
    """

    def __init__(
        self,
        seed_policy: SeedPolicy | None = None,
        initial_seed: int = 1,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.current_data_seed = int(initial_seed)
        self.current_global_sd: Optional[dict[str, torch.Tensor]] = None

        if seed_policy is None:
            p_key = random.choice(list(SEED_POLICIES.keys()))
            self.seed_policy: SeedPolicy = SEED_POLICIES[p_key]()
            self.seed_policy_name: str = p_key
            print(f"[{self.__class__.__name__}] Selected seed policy: {p_key}")
        else:
            self.seed_policy = seed_policy
            self.seed_policy_name = getattr(
                seed_policy, "__class__", type(seed_policy)
            ).__name__

    @staticmethod
    def _default_seed_policy(server_round: int, current_seed: int) -> int:
        if server_round == 1 or (server_round - 1) % 5 == 0:
            return server_round
        return current_seed

    def update_data_seed(self, server_round: int) -> int:
        self.current_data_seed = int(
            self.seed_policy(server_round, self.current_data_seed)
        )
        return self.current_data_seed

    @staticmethod
    def _clone_state_dict(
        state_dict: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    def _cache_arrays(self, arrays: Optional[ArrayRecord]) -> None:
        if arrays is not None:
            self.current_global_sd = self._clone_state_dict(
                arrays.to_torch_state_dict()
            )

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        self._cache_arrays(arrays)
        data_seed = self.update_data_seed(server_round)

        round_config = (
            ConfigRecord(dict(config)) if config is not None else ConfigRecord()
        )
        round_config["data_seed"] = data_seed
        round_config["server-round"] = server_round

        return super().configure_train(server_round, arrays, round_config, grid)

    def configure_evaluate(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        round_config = (
            ConfigRecord(dict(config)) if config is not None else ConfigRecord()
        )
        round_config["data_seed"] = self.current_data_seed
        round_config["server-round"] = server_round

        return super().configure_evaluate(server_round, arrays, round_config, grid)

    # ------------------------------------------------------------------
    # Helper methods cho cac thuat toan tong hop ke thua MyCustomStrategy
    # ------------------------------------------------------------------

    @staticmethod
    def filter_valid_replies(replies: Iterable[Message]) -> list[Message]:
        return [msg for msg in replies if msg.has_content() and not msg.has_error()]

    @staticmethod
    def normalize_weights(weights: Sequence[float], count: int) -> list[float]:
        if count <= 0:
            return []
        total_w = float(sum(weights))
        if total_w <= 0.0:
            return [1.0 / count] * count
        return [float(w) / total_w for w in weights]

    def _build_train_messages(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        node_ids: list[int],
    ) -> Iterable[Message]:
        self._cache_arrays(arrays)
        data_seed = self.update_data_seed(server_round)
        round_config = (
            ConfigRecord(dict(config)) if config is not None else ConfigRecord()
        )
        round_config["data_seed"] = data_seed
        round_config["server-round"] = server_round
        record = RecordDict(
            {self.arrayrecord_key: arrays, self.configrecord_key: round_config}
        )
        return self._construct_messages(record, node_ids, MessageType.TRAIN)

    @staticmethod
    def weighted_state_dict_average(
        state_dicts: Sequence[Mapping[str, torch.Tensor]],
        weights: Sequence[float],
    ) -> dict[str, torch.Tensor]:
        if not state_dicts:
            raise ValueError("state_dicts must be non-empty")
        norm_weights = MyCustomStrategy.normalize_weights(weights, len(state_dicts))
        aggregated: dict[str, torch.Tensor] = {}
        for key, ref_tensor in state_dicts[0].items():
            if not ref_tensor.is_floating_point():
                aggregated[key] = ref_tensor.detach().cpu().clone()
                continue
            acc = torch.zeros_like(ref_tensor, dtype=torch.float32, device="cpu")
            for w, sd in zip(norm_weights, state_dicts):
                acc += w * sd[key].detach().float().cpu()
            aggregated[key] = acc.to(ref_tensor.dtype)
        return aggregated

    @staticmethod
    def aggregate_weighted_replies(
        valid_replies: list[Message],
        weights: list[float],
        loss_key: str = "train_loss",
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        if not valid_replies:
            return None, None
        norm_weights = MyCustomStrategy.normalize_weights(weights, len(valid_replies))
        state_dicts = [
            msg.content["arrays"].to_torch_state_dict() for msg in valid_replies
        ]
        agg_sd = MyCustomStrategy.weighted_state_dict_average(state_dicts, norm_weights)
        avg_loss = sum(
            w * float(msg.content["metrics"][loss_key])
            for w, msg in zip(norm_weights, valid_replies)
            if loss_key in msg.content["metrics"]
        )
        return ArrayRecord(agg_sd), MetricRecord({loss_key: float(avg_loss)})

    def weighted_train_loss(
        self,
        valid_replies: list[Message],
        weights: Optional[Sequence[float]] = None,
        loss_key: str = "train_loss",
    ) -> float:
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

    @staticmethod
    def _is_trainable_float_key(key: str, tensor: torch.Tensor) -> bool:
        return tensor.is_floating_point() and not (
            key.endswith(".running_mean") or key.endswith(".running_var")
        )

    @staticmethod
    def flatten_state_dict(
        state_dict: Mapping[str, torch.Tensor], include_bn_stats: bool = False
    ) -> torch.Tensor:
        parts = [
            v.detach().float().cpu().reshape(-1)
            for k, v in state_dict.items()
            if (
                v.is_floating_point()
                if include_bn_stats
                else MyCustomStrategy._is_trainable_float_key(k, v)
            )
        ]
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.float32)

    @staticmethod
    def apply_flat_update(
        base_state_dict: Mapping[str, torch.Tensor],
        flat_direction: torch.Tensor,
        step_scale: float = -1.0,
        fallback_state_dicts: Sequence[Mapping[str, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor]:
        updated: dict[str, torch.Tensor] = {}
        offset = 0
        direction_cpu = flat_direction.detach().float().cpu()
        for key, ref_tensor in base_state_dict.items():
            if not ref_tensor.is_floating_point():
                updated[key] = ref_tensor.detach().cpu().clone()
                continue
            if not MyCustomStrategy._is_trainable_float_key(key, ref_tensor):
                if fallback_state_dicts:
                    acc = torch.zeros_like(ref_tensor, dtype=torch.float32, device="cpu")
                    inv_k = 1.0 / float(len(fallback_state_dicts))
                    for sd in fallback_state_dicts:
                        acc += inv_k * sd[key].detach().float().cpu()
                    updated[key] = acc.to(ref_tensor.dtype)
                else:
                    updated[key] = ref_tensor.detach().cpu().clone()
                continue
            numel = ref_tensor.numel()
            delta = direction_cpu[offset : offset + numel].reshape(ref_tensor.shape)
            val = ref_tensor.detach().float().cpu() + float(step_scale) * delta
            updated[key] = val.to(ref_tensor.dtype)
            offset += numel
        return updated

    @staticmethod
    def state_dict_l1_distance(
        a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]
    ) -> float:
        l1_sum = 0.0
        for k, va in a.items():
            if va.is_floating_point() and k in b:
                diff = va.detach().float().cpu() - b[k].detach().float().cpu()
                l1_sum += float(torch.sum(torch.abs(diff)).item())
        return l1_sum

    @staticmethod
    def state_dict_l2_distance(
        a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]
    ) -> float:
        sq_sum = 0.0
        for k, va in a.items():
            if va.is_floating_point() and k in b:
                diff = va.detach().float().cpu() - b[k].detach().float().cpu()
                sq_sum += float(torch.sum(diff * diff).item())
        return float(sq_sum ** 0.5)

    @staticmethod
    def find_last_linear_weight_key(state_dict: Mapping[str, torch.Tensor]) -> str:
        weight_2d_keys = [
            k for k, v in state_dict.items() if k.endswith(".weight") and v.ndim == 2
        ]
        if not weight_2d_keys:
            raise ValueError("No 2D linear layer weight found in state_dict")
        return weight_2d_keys[-1]

    @staticmethod
    def apply_shock_damping(
        prev_state_dict: Mapping[str, torch.Tensor],
        agg_state_dict: Mapping[str, torch.Tensor],
        eta: float = 0.7,
    ) -> dict[str, torch.Tensor]:
        """Shock Damping (5.2): blend ``w_t = (1 - eta) * w_{t-1} + eta * w_agg`` on shock rounds."""
        eta = float(min(max(eta, 0.0), 1.0))
        damped: dict[str, torch.Tensor] = {}
        for key, agg_t in agg_state_dict.items():
            if not agg_t.is_floating_point() or key not in prev_state_dict:
                damped[key] = agg_t.detach().cpu().clone()
                continue
            prev_t = prev_state_dict[key].detach().float().cpu()
            cur_t = agg_t.detach().float().cpu()
            damped[key] = ((1.0 - eta) * prev_t + eta * cur_t).to(agg_t.dtype)
        return damped

    def reset_stateful_buffers(self) -> None:
        """Reset optional stateful EMA/momentum caches when switching aggregators after drift."""
        for attr in ("client_momentum", "gamma_ema", "smooth_angles", "client_rounds", "client_r", "prev_params"):
            buf = getattr(self, attr, None)
            if isinstance(buf, dict):
                buf.clear()
