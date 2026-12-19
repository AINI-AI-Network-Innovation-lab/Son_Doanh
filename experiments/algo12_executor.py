"""Unified 12-Algorithm (`T1..T6`) + Baselines (`FedAvg`, `MOON`) Flower Executor & Claude Router.

Supports both **CIFAR-10 (`num_classes=10`)** and **CIFAR-100 (`num_classes=100`)** across all
shared backbones (`simplecnn`, `resnet20`, `resnet18`, `splitcnn`, `contrastivecnn`):
  - Baselines                  : `FedAvg`, `MOON` (Li et al., CVPR 2021 — Model-Contrastive FL)
  - T1_Data_Label_Distribution : 1. FedDisco, 2. FedImp, 3. FedLA
  - T2_Loss_Based              : 4. FedGBE,   5. FedA2W
  - T3_Pre_Update_Gradient     : 6. FedAAW
  - T4_Update_Gradient_Alignment: 7. FedAWARE, 8. FedAWA, 9. FedMGDA+
  - T5_Parameter_Cloud         : 10. RegSimAgg, 11. FedCW
  - T6_Last_Layer_Geometry     : 12. ShapFed-WA
  - Claude Meta-Selector       : `ClaudeSelector` (`DynamicClaudeStrategyRouter`)
"""

from __future__ import annotations

import copy
import pathlib
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from common.app_utils import SignalFn, _load_client_loaders, _resolve_model_cls, standard_client_train
from common.data import (
    compute_label_counts,
    compute_label_distribution,
    compute_shannon_entropy,
    load_cifar10_partition,
)
from common.dynamic_data import (
    get_dataset_num_classes,
    load_dynamic_cifar10_partition,
    normalize_dataset_name,
    select_round_strategy,
)
from common.models import SimpleCNN
from common.strategy_base import StatefulGlobalStrategy, WeightedFedAvg
from common.training import (
    compute_full_batch_grad_norm_sq,
    get_device,
    state_dict_l2_distance,
    train_ce,
)
from experiments.extract_client_signals_550 import invoke_client_signal_extractor
from llm_selector.algo_catalog import (
    ALL12_BY_ID,
    ALL12_CATALOG,
    AlgoEntry,
    instantiate_strategy,
)
from llm_selector.client_signals import (
    DEFAULT_CLIENT_SKETCH_SEED,
    PUBLIC_RFF_SEED,
    SIGNAL_NAMES,
    extract_client_signals_from_splits,
)
from llm_selector.claude_client import DEFAULT_CLAUDE_MODEL, ClaudeAlgoSelector
from llm_selector.drift_gate import DEFAULT_DRIFT_THRESHOLD, SignalDriftDetector
from llm_selector.fast_ops import fast_jsd_bound_disagreement
from llm_selector.merger import load_jsonl_samples
from llm_selector.prompt_builder import resolve_default_dataset_path

ALL12_BY_NAME_LOWER: dict[str, AlgoEntry] = {e.name.lower(): e for e in ALL12_CATALOG}
ALL12_NAMES: list[str] = [e.name for e in ALL12_CATALOG]


class LocalFlowerGrid:
    """Minimal synchronous Flower Grid adapter for single-process simulation."""

    def __init__(self, num_nodes: int) -> None:
        self._node_ids = list(range(int(num_nodes)))

    def get_node_ids(self) -> list[int]:
        return list(self._node_ids)


# ---------------------------------------------------------------------------
# Client-Side Signal Hooks for T1, T2, T3 (Algorithms 1..6)
# ---------------------------------------------------------------------------


def _resolve_num_classes_from_ctx(context: Context) -> int:
    ds_name = normalize_dataset_name(str(context.run_config.get("dataset-name", "cifar10")))
    return int(context.run_config.get("num-classes", get_dataset_num_classes(ds_name)))


def _disco_signal(
    model: torch.nn.Module,
    trainloader: Any,
    train_labels: list[int],
    context: Context,
    device: torch.device,
) -> dict[str, Any]:
    """Alg. 1 (`FedDisco`): L1 label distribution discrepancy `d_k = sum_c |p_k(c) - 1/C|`."""
    del model, trainloader, device
    num_classes = _resolve_num_classes_from_ctx(context)
    dist = compute_label_distribution(train_labels, num_classes=num_classes)
    unif = np.full(num_classes, 1.0 / float(num_classes), dtype=np.float64)
    discrepancy = float(np.sum(np.abs(dist - unif))) if len(train_labels) > 0 else 0.0
    return {"discrepancy": discrepancy}


def _imp_signal(
    model: torch.nn.Module,
    trainloader: Any,
    train_labels: list[int],
    context: Context,
    device: torch.device,
) -> dict[str, Any]:
    """Alg. 2 (`FedImp`): normalized Shannon entropy `S_k in [0, 1]`."""
    del model, trainloader, device
    num_classes = _resolve_num_classes_from_ctx(context)
    dist = compute_label_distribution(train_labels, num_classes=num_classes)
    return {"label_entropy": float(compute_shannon_entropy(dist, normalize=True))}


def _la_signal(
    model: torch.nn.Module,
    trainloader: Any,
    train_labels: list[int],
    context: Context,
    device: torch.device,
) -> dict[str, Any]:
    """Alg. 3 (`FedLA`): per-class sample counts `S(c_k, l_j)`."""
    del model, trainloader, device
    num_classes = _resolve_num_classes_from_ctx(context)
    counts = compute_label_counts(train_labels, num_classes=num_classes)
    return {"label_counts": [int(c) for c in counts]}


def _gbe_signal(
    model: torch.nn.Module,
    trainloader: Any,
    train_labels: list[int],
    context: Context,
    device: torch.device,
) -> dict[str, Any]:
    """Alg. 4 (`FedGBE`): Hellinger generalization bound disagreement `eta_k` on global model."""
    del train_labels
    eta_k = fast_jsd_bound_disagreement(
        model,
        trainloader,
        device,
        hellinger_eps=float(context.run_config.get("hellinger-eps", 0.2)),
        num_delta_points=int(context.run_config.get("num-delta-points", 10)),
        bound_m=float(context.run_config.get("loss-bound-m", 1.0)),
    )
    return {"bound_disagreement": float(eta_k)}


def _aaw_signal(
    model: torch.nn.Module,
    trainloader: Any,
    train_labels: list[int],
    context: Context,
    device: torch.device,
) -> dict[str, Any]:
    """Alg. 6 (`FedAAW`): pre-update full-batch squared gradient norm `||grad F_k(w_t)||_2^2`."""
    del train_labels, context
    return {"grad_norm_sq": float(compute_full_batch_grad_norm_sq(model, trainloader, device))}


SIGNAL_HOOK_BY_ALGO_ID: dict[int, SignalFn | None] = {
    1: _disco_signal,  # FedDisco
    2: _imp_signal,    # FedImp
    3: _la_signal,     # FedLA
    4: _gbe_signal,    # FedGBE
    5: None,           # FedA2W uses `train_loss` emitted by default
    6: _aaw_signal,    # FedAAW
    7: None,           # FedAWARE
    8: None,           # FedAWA
    9: None,           # FedMGDA+
    10: None,          # RegSimAgg
    11: None,          # FedCW
    12: None,          # ShapFed-WA
}


def _resolve_client_trainloader(
    msg: Message,
    context: Context,
    augment: bool,
):
    """Resolve client `(trainloader, train_labels)` for dynamic, static-combo, or static-Dirichlet runs."""
    p_override = context.run_config.get("static-partition-name")
    t_override = context.run_config.get("static-transform-name")
    dataset_name = normalize_dataset_name(str(context.run_config.get("dataset-name", "cifar10")))

    if not p_override and not t_override:
        trainloader, _, train_labels = _load_client_loaders(msg, context, augment=augment)
        return trainloader, train_labels

    cifar_stats = bool(context.run_config.get("cifar-stats", augment))
    srv_rnd = 0 if bool(context.run_config.get("use-raw-combo-seed", False)) else 1
    trainloader, _, train_labels, _ = load_dynamic_cifar10_partition(
        partition_id=int(context.node_config["partition-id"]),
        num_partitions=int(context.node_config["num-partitions"]),
        batch_size=int(context.run_config["batch-size"]),
        server_round=srv_rnd,
        base_seed=int(context.run_config.get("seed", 42)),
        alpha=float(context.run_config.get("dataset-alpha", 0.3)),
        augment=augment,
        cifar_stats=cifar_stats,
        partition_name_override=str(p_override) if p_override else "inner_dirichlet",
        transform_name_override=str(t_override) if t_override else "identity",
        dataset_name=dataset_name,
    )
    return trainloader, train_labels


def _client_train_with_combo_support(
    msg: Message,
    context: Context,
    model_cls: Any = SimpleCNN,
    signal_fn: SignalFn | None = None,
) -> Message:
    """Extend `standard_client_train` to support both CIFAR-10/CIFAR-100 and static-combo partitions."""
    p_override = context.run_config.get("static-partition-name")
    t_override = context.run_config.get("static-transform-name")
    if not p_override and not t_override:
        return standard_client_train(msg, context, model_cls=model_cls, signal_fn=signal_fn)

    resolved_cls = _resolve_model_cls(context, fallback=model_cls)
    model = resolved_cls()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = get_device()

    augment = bool(context.run_config.get("data-augment", False))
    weight_decay = float(context.run_config.get("weight-decay", 0.0))
    trainloader, train_labels = _resolve_client_trainloader(msg, context, augment=augment)

    extra_metrics = (
        signal_fn(model, trainloader, train_labels, context, device)
        if signal_fn is not None
        else {}
    )
    train_loss = train_ce(
        model=model,
        trainloader=trainloader,
        epochs=int(context.run_config["local-epochs"]),
        lr=float(msg.content["config"]["lr"]),
        device=device,
        weight_decay=weight_decay,
    )
    metrics = MetricRecord(
        {
            "train_loss": float(train_loss),
            "num-examples": len(trainloader.dataset),
            **extra_metrics,
        }
    )
    return Message(
        content=RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics}),
        reply_to=msg,
    )


def build_client_train_fn_for_algo(
    algo_id: int | None,
    model_cls: Any = SimpleCNN,
) -> Callable[[Message, Context], Message]:
    """Return a Flower `client_train_fn(msg, ctx)` tailored to `algo_id` (`None` for vanilla `FedAvg`)."""
    sig_fn = SIGNAL_HOOK_BY_ALGO_ID.get(algo_id) if algo_id is not None else None

    def _train_fn(msg: Message, ctx: Context) -> Message:
        return _client_train_with_combo_support(
            msg, ctx, model_cls=model_cls, signal_fn=sig_fn
        )

    return _train_fn


# ---------------------------------------------------------------------------
# Baseline: Canonical MOON (Li et al., CVPR 2021) on Any Shared Backbone
# ---------------------------------------------------------------------------


class MOONStrategy(WeightedFedAvg):
    """Canonical MOON server strategy: broadcasts `moon-mu` & `moon-temperature`, aggregates via FedAvg."""

    def __init__(
        self,
        moon_mu: float = 1.0,
        temperature: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.moon_mu = float(moon_mu)
        self.temperature = float(temperature)

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        config["server-round"] = int(server_round)
        config["moon-mu"] = self.moon_mu
        config["moon-temperature"] = self.temperature
        return super().configure_train(server_round, arrays, config, grid)


def _find_last_linear_module(model: nn.Module) -> nn.Linear:
    last_linear: nn.Linear | None = None
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            last_linear = mod
    if last_linear is None:
        raise ValueError(f"Model {type(model).__name__} has no nn.Linear classifier head for MOON")
    return last_linear


def _forward_logits_and_features(
    model: nn.Module,
    images: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass and return `(logits, penultimate_representation_z)` on any shared backbone."""
    captured: list[torch.Tensor] = []
    last_linear = _find_last_linear_module(model)

    def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor):
            captured.append(inputs[0])

    handle = last_linear.register_forward_pre_hook(_pre_hook)
    try:
        out = model(images)
    finally:
        handle.remove()

    if isinstance(out, tuple) and len(out) >= 2:
        return out[0], out[1]
    if not captured:
        raise RuntimeError(f"Failed to capture penultimate features from {type(model).__name__}")
    z = captured[-1]
    if z.ndim > 2:
        z = torch.flatten(z, 1)
    return out, z


def train_moon_shared_backbone(
    *,
    model: nn.Module,
    global_model: nn.Module,
    prev_model: nn.Module,
    trainloader: Any,
    epochs: int,
    lr: float,
    device: torch.device,
    moon_mu: float = 1.0,
    temperature: float = 0.5,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> float:
    """Train `model` with Cross-Entropy + MOON model-contrastive loss (Li et al., CVPR 2021)."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )

    model.to(device)
    global_model.to(device)
    prev_model.to(device)
    model.train()
    global_model.eval()
    prev_model.eval()
    for p in global_model.parameters():
        p.requires_grad_(False)
    for p in prev_model.parameters():
        p.requires_grad_(False)

    temp = max(float(temperature), 1e-6)
    mu = float(moon_mu)
    running_loss = 0.0
    steps = 0

    for _ in range(int(epochs)):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()

            logits, z = _forward_logits_and_features(model, images)
            loss_ce = criterion(logits, labels)

            if mu > 0.0:
                with torch.no_grad():
                    _, z_glob = _forward_logits_and_features(global_model, images)
                    _, z_prev = _forward_logits_and_features(prev_model, images)
                sim_pos = F.cosine_similarity(z, z_glob, dim=-1).unsqueeze(1) / temp
                sim_neg = F.cosine_similarity(z, z_prev, dim=-1).unsqueeze(1) / temp
                con_logits = torch.cat([sim_pos, sim_neg], dim=1)
                con_labels = torch.zeros(con_logits.size(0), dtype=torch.long, device=device)
                loss = loss_ce + mu * criterion(con_logits, con_labels)
            else:
                loss = loss_ce

            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

    return running_loss / max(1, steps)


def build_moon_client_train_fn(
    model_cls: Any = SimpleCNN,
) -> Callable[[Message, Context], Message]:
    """Return a Flower `client_train_fn(msg, ctx)` executing MOON on the exact shared backbone."""

    def _moon_train_fn(msg: Message, context: Context) -> Message:
        resolved_cls = _resolve_model_cls(context, fallback=model_cls)
        global_sd = msg.content["arrays"].to_torch_state_dict()

        model = resolved_cls()
        model.load_state_dict(global_sd)
        global_model = copy.deepcopy(model)

        prev_model = resolved_cls()
        if "moon_prev_arrays" in context.state.array_records:
            prev_sd = context.state.array_records["moon_prev_arrays"].to_torch_state_dict()
            prev_model.load_state_dict(prev_sd)
        else:
            prev_model.load_state_dict(global_sd)

        device = get_device()
        augment = bool(context.run_config.get("data-augment", False))
        weight_decay = float(context.run_config.get("weight-decay", 0.0))
        moon_mu = float(
            msg.content["config"].get("moon-mu", context.run_config.get("moon-mu", 1.0))
        )
        temperature = float(
            msg.content["config"].get(
                "moon-temperature", context.run_config.get("moon-temperature", 0.5)
            )
        )
        trainloader, _ = _resolve_client_trainloader(msg, context, augment=augment)

        train_loss = train_moon_shared_backbone(
            model=model,
            global_model=global_model,
            prev_model=prev_model,
            trainloader=trainloader,
            epochs=int(context.run_config["local-epochs"]),
            lr=float(msg.content["config"]["lr"]),
            device=device,
            moon_mu=moon_mu,
            temperature=temperature,
            weight_decay=weight_decay,
        )

        updated_arrays = ArrayRecord(model.state_dict())
        context.state.array_records["moon_prev_arrays"] = updated_arrays
        metrics = MetricRecord(
            {
                "train_loss": float(train_loss),
                "num-examples": len(trainloader.dataset),
            }
        )
        return Message(
            content=RecordDict({"arrays": updated_arrays, "metrics": metrics}),
            reply_to=msg,
        )

    return _moon_train_fn


def build_moon_baseline(
    moon_mu: float = 1.0,
    temperature: float = 0.5,
    fraction_train: float = 1.0,
    fraction_evaluate: float = 1.0,
) -> MOONStrategy:
    """Return canonical `MOONStrategy` baseline."""
    return MOONStrategy(
        moon_mu=float(moon_mu),
        temperature=float(temperature),
        fraction_train=float(fraction_train),
        fraction_evaluate=float(fraction_evaluate),
    )


def build_fedavg_baseline(
    fraction_train: float = 1.0,
    fraction_evaluate: float = 1.0,
) -> FedAvg:
    """Return standard `FedAvg` baseline strategy."""
    return FedAvg(
        fraction_train=float(fraction_train),
        fraction_evaluate=float(fraction_evaluate),
    )


# ---------------------------------------------------------------------------
# Strategy Catalog Helpers & Live `t = 0` Client Signal Extraction
# ---------------------------------------------------------------------------


def resolve_algo_entry(name_or_id: str | int) -> AlgoEntry:
    """Resolve an algorithm by integer ID `1..12` or case-insensitive name (`FedDisco`..`ShapFed-WA`)."""
    if isinstance(name_or_id, int) or str(name_or_id).strip().isdigit():
        aid = int(name_or_id)
        if aid not in ALL12_BY_ID:
            raise KeyError(f"Unknown algorithm ID {aid}; valid IDs are 1..12")
        return ALL12_BY_ID[aid]
    key = str(name_or_id).strip().lower()
    if key not in ALL12_BY_NAME_LOWER:
        raise KeyError(
            f"Unknown algorithm '{name_or_id}'. Valid 12 algorithms: {ALL12_NAMES}"
        )
    return ALL12_BY_NAME_LOWER[key]


def build_algo12_strategy_and_cfg(
    entry: AlgoEntry,
    base_run_cfg: dict[str, Any],
    *,
    seed: int = 42,
    fraction_train: float = 1.0,
    fraction_evaluate: float = 1.0,
    reg_window_size: int | None = None,
    reg_start_round: int | None = None,
    mgda_server_lr: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate one of the 12 `T1..T6` strategies with merged `run_cfg` and dataset-aware `num-classes`."""
    strategy, app_cfg = instantiate_strategy(
        entry,
        seed=int(seed),
        fraction_train=float(fraction_train),
        fraction_evaluate=float(fraction_evaluate),
    )
    ds_name = normalize_dataset_name(str(base_run_cfg.get("dataset-name", "cifar10")))
    num_classes = int(base_run_cfg.get("num-classes", get_dataset_num_classes(ds_name)))

    merged_cfg = {
        **app_cfg,
        **base_run_cfg,
        "dataset-name": ds_name,
        "num-classes": num_classes,
    }
    if hasattr(strategy, "num_classes"):
        strategy.num_classes = num_classes

    if entry.name == "RegSimAgg":
        if reg_window_size is not None and reg_window_size > 0:
            strategy.window_size = int(reg_window_size)
            merged_cfg["window-size"] = int(reg_window_size)
        if reg_start_round is not None:
            strategy.reg_start_round = int(reg_start_round)
            merged_cfg["reg-start-round"] = int(reg_start_round)
    elif entry.name == "FedMGDA+" and mgda_server_lr is not None:
        strategy.server_lr = float(mgda_server_lr)
        merged_cfg["server-lr"] = float(mgda_server_lr)

    return strategy, merged_cfg


def extract_live_client_signals_for_run(
    run_cfg: dict[str, Any],
    *,
    server_round: int = 1,
    device: torch.device | str = "auto",
) -> dict[str, Any]:
    """Extract the 15 privacy-safe client signals (`[15 x K]`) on CIFAR-10 or CIFAR-100."""
    if isinstance(device, str):
        if device == "auto":
            dev_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev_obj = torch.device(device)
    else:
        dev_obj = device

    ds_name = normalize_dataset_name(str(run_cfg.get("dataset-name", "cifar10")))
    num_classes = int(run_cfg.get("num-classes", get_dataset_num_classes(ds_name)))
    num_partitions = int(run_cfg.get("num-partitions", 10))
    alpha = float(run_cfg.get("dataset-alpha", 0.3))
    base_seed = int(run_cfg.get("seed", 42))

    # Case 1: Dynamic per-round (partition, transform) from 11x5 registry
    if bool(run_cfg.get("dynamic-partition", False)):
        schedule_mode = str(run_cfg.get("dynamic-schedule-mode", "random"))
        phase_len = int(run_cfg.get("dynamic-phase-len", 5))
        p_name, t_name, r_seed = select_round_strategy(
            server_round=int(server_round),
            base_seed=base_seed,
            schedule_mode=schedule_mode,
            phase_len=phase_len,
        )
        extracted = invoke_client_signal_extractor(
            partition_name=p_name,
            transform_name=t_name,
            seed=r_seed,
            num_partitions=num_partitions,
            alpha=alpha,
            device=dev_obj,
            dataset_name=ds_name,
        )
        sig_mat = extracted["data_signals"] if "data_signals" in extracted else extracted["X_signals"]
        sig_sum = (
            extracted["data_signals_summary"]
            if "data_signals_summary" in extracted
            else extracted["X_summary"]
        )
        return {
            "dataset_name": ds_name,
            "num_classes": num_classes,
            "partition_name": p_name,
            "transform_name": t_name,
            "round_seed": r_seed,
            "signal_names": extracted["signal_names"],
            "data_signals": sig_mat,
            "data_signals_summary": sig_sum,
        }

    # Case 2: Static combo partition from 11x5 registry
    p_override = run_cfg.get("static-partition-name")
    t_override = run_cfg.get("static-transform-name")
    if p_override or t_override:
        p_name = str(p_override) if p_override else "inner_dirichlet"
        t_name = str(t_override) if t_override else "identity"
        eff_seed = (
            base_seed
            if bool(run_cfg.get("use-raw-combo-seed", False))
            else int(base_seed + 1 * 1009)
        )
        extracted = invoke_client_signal_extractor(
            partition_name=p_name,
            transform_name=t_name,
            seed=eff_seed,
            num_partitions=num_partitions,
            alpha=alpha,
            device=dev_obj,
            dataset_name=ds_name,
        )
        sig_mat = extracted["data_signals"] if "data_signals" in extracted else extracted["X_signals"]
        sig_sum = (
            extracted["data_signals_summary"]
            if "data_signals_summary" in extracted
            else extracted["X_summary"]
        )
        return {
            "dataset_name": ds_name,
            "num_classes": num_classes,
            "partition_name": p_name,
            "transform_name": t_name,
            "round_seed": eff_seed,
            "signal_names": extracted["signal_names"],
            "data_signals": sig_mat,
            "data_signals_summary": sig_sum,
        }

    # Case 3: Standard static Dirichlet loader (`common.data.load_cifar10_partition`)
    splits: list[tuple[torch.Tensor, np.ndarray]] = []
    for cid in range(num_partitions):
        tr_loader, _, _ = load_cifar10_partition(
            partition_id=cid,
            num_partitions=num_partitions,
            batch_size=512,
            alpha=alpha,
            seed=base_seed,
            augment=False,
            cifar_stats=False,
            dataset_name=ds_name,
        )
        imgs_list: list[torch.Tensor] = []
        lbls_list: list[np.ndarray] = []
        for batch in tr_loader:
            imgs_0_1 = (batch["img"].detach().cpu().float() * 0.5 + 0.5).clamp(0.0, 1.0)
            imgs_list.append(imgs_0_1)
            lbls_list.append(batch["label"].detach().cpu().numpy().astype(np.int64))
        c_imgs = torch.cat(imgs_list, dim=0) if imgs_list else torch.empty((0, 3, 32, 32))
        c_lbls = np.concatenate(lbls_list, axis=0) if lbls_list else np.empty((0,), dtype=np.int64)
        splits.append((c_imgs, c_lbls))

    res = extract_client_signals_from_splits(
        client_splits=splits,
        num_classes=num_classes,
        device=dev_obj,
        public_rff_seed=PUBLIC_RFF_SEED,
        client_sketch_seed=DEFAULT_CLIENT_SKETCH_SEED + base_seed,
        round_digits=6,
        summary_digits=4,
    )
    raw_sig = res["data_signals"] if "data_signals" in res else res["X_signals"]
    raw_sum = res["data_signals_summary"] if "data_signals_summary" in res else res["X_summary"]
    return {
        "dataset_name": ds_name,
        "num_classes": num_classes,
        "partition_name": f"{ds_name}_dirichlet_alpha{alpha}",
        "transform_name": "identity",
        "round_seed": base_seed,
        "signal_names": [str(s) for s in res.get("signal_names", SIGNAL_NAMES)],
        "data_signals": [[round(float(v), 6) for v in row] for row in raw_sig],
        "data_signals_summary": raw_sum,
    }


# ---------------------------------------------------------------------------
# Clean IID Baseline Warm-Start (`w_iid`) & Drift-Gated Claude Strategy Router
# ---------------------------------------------------------------------------

VALID_DRIFT_RESET_MODES: tuple[str, ...] = ("none", "iid_init", "best_anchor")


def build_iid_warmstart_weights(
    *,
    model_cls: Any,
    initial_sd: dict[str, torch.Tensor],
    base_run_cfg: dict[str, Any],
    iid_rounds: int,
    lr: float,
    task_identity_cls: Any,
    cache_dir: str | pathlib.Path | None = None,
    testloader: Any | None = None,
) -> tuple[dict[str, torch.Tensor], float | None]:
    """Pre-train (or load cached) clean IID baseline weights `w_iid` using FedAvg on `balanced_iid + identity`."""
    n_rounds = max(0, int(iid_rounds))
    if n_rounds <= 0:
        return {k: v.detach().cpu().clone() for k, v in initial_sd.items()}, None

    ds_name = normalize_dataset_name(str(base_run_cfg.get("dataset-name", "cifar10")))
    model_name = str(base_run_cfg.get("model-name", "resnet20"))
    num_partitions = int(base_run_cfg.get("num-partitions", 10))
    local_epochs = int(base_run_cfg.get("local-epochs", 2))
    seed = int(base_run_cfg.get("seed", 42))

    cache_file: pathlib.Path | None = None
    if cache_dir is not None:
        cdir = pathlib.Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_file = cdir / f"w_iid_{ds_name}_{model_name}_k{num_partitions}_e{local_epochs}_r{n_rounds}_s{seed}.pt"
        if cache_file.is_file():
            payload = torch.load(cache_file, map_location="cpu", weights_only=False)
            sd = {
                k: v.detach().cpu().to(initial_sd[k].dtype).clone()
                if k in initial_sd
                else v.detach().cpu().clone()
                for k, v in payload["state_dict"].items()
            }
            cached_acc = payload.get("test_acc")
            print(
                f"[IID Warm-Start] Loaded cached w_iid ({cache_file.name}"
                + (f", IID TestAcc={cached_acc * 100:.2f}%" if cached_acc is not None else "")
                + ")",
                flush=True,
            )
            return sd, (float(cached_acc) if cached_acc is not None else None)

    print(
        f"[IID Warm-Start] Pre-training clean w_iid on {ds_name.upper()} (balanced_iid + identity, "
        f"{n_rounds} FedAvg rounds, model={model_name})...",
        flush=True,
    )
    iid_cfg = dict(base_run_cfg)
    iid_cfg["dynamic-partition"] = False
    iid_cfg["static-partition-name"] = "balanced_iid"
    iid_cfg["static-transform-name"] = "identity"
    iid_cfg["use-raw-combo-seed"] = True

    strat = build_fedavg_baseline(1.0, 1.0)
    train_fn = build_client_train_fn_for_algo(None, model_cls=model_cls)
    grid = LocalFlowerGrid(num_partitions)
    arrays = ArrayRecord({k: v.detach().cpu().clone() for k, v in initial_sd.items()})
    node_states = {cid: RecordDict() for cid in range(num_partitions)}

    task_identity_cls.run_id = 1
    task_identity_cls.task_id = 1
    for rnd in range(1, n_rounds + 1):
        cfg = ConfigRecord({"lr": float(lr), "server-round": rnd})
        task_identity_cls.node_id = 0
        msgs = list(strat.configure_train(rnd, arrays, cfg, grid))
        replies = []
        for m in msgs:
            if "server-round" not in m.content["config"]:
                m.content["config"]["server-round"] = rnd
            cid = int(m.metadata.dst_node_id)
            task_identity_cls.node_id = cid
            ctx = Context(
                run_id=1,
                node_id=cid,
                node_config={"partition-id": cid, "num-partitions": num_partitions},
                state=node_states[cid],
                run_config=iid_cfg,
            )
            replies.append(train_fn(m, ctx))
        task_identity_cls.node_id = 0
        agg_arrays, _ = strat.aggregate_train(rnd, replies)
        if agg_arrays is not None:
            arrays = agg_arrays

    w_iid_sd = {
        k: v.detach().cpu().to(initial_sd[k].dtype).clone()
        if k in initial_sd
        else v.detach().cpu().clone()
        for k, v in arrays.to_torch_state_dict().items()
    }
    iid_acc: float | None = None
    if testloader is not None:
        from common.training import test_model as _test_model

        ev_model = model_cls()
        ev_model.load_state_dict(w_iid_sd)
        _, acc_val = _test_model(ev_model, testloader, get_device())
        iid_acc = float(acc_val)
        print(f"[IID Warm-Start] Ready w_iid | Global Clean TestAcc = {iid_acc * 100:.2f}%", flush=True)

    if cache_file is not None:
        torch.save({"state_dict": w_iid_sd, "test_acc": iid_acc}, cache_file)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return w_iid_sd, iid_acc


class DynamicClaudeStrategyRouter:
    """Maintains all 12 (`T1..T6`) strategy instances with Server-side Drift Gate & instant `w_iid` reset."""

    def __init__(
        self,
        *,
        base_run_cfg: dict[str, Any],
        model_cls: Any,
        selector: ClaudeAlgoSelector | None = None,
        claude_model: str = DEFAULT_CLAUDE_MODEL,
        dataset_path: str | pathlib.Path | None = None,
        retrieval_mode: str = "knn",
        top_k_examples: int = 60,
        signal_repr: str = "summary",
        reselect_every_round: bool = True,
        exclude_matching_combo: bool = False,
        exclude_exact_sample: bool = True,
        drift_threshold: float = 0.0,
        drift_reset_mode: str = "none",
        drift_cooldown_rounds: int = 0,
        w_iid_sd: dict[str, torch.Tensor] | None = None,
        seed: int = 42,
        fraction_train: float = 1.0,
        fraction_evaluate: float = 1.0,
        reg_window_size: int | None = None,
        reg_start_round: int | None = None,
        mgda_server_lr: float | None = None,
        signal_device: torch.device | str = "auto",
    ) -> None:
        reset_mode = str(drift_reset_mode or "none").strip().lower()
        if reset_mode not in VALID_DRIFT_RESET_MODES:
            raise ValueError(
                f"Invalid drift_reset_mode='{drift_reset_mode}'. Choose from {VALID_DRIFT_RESET_MODES}."
            )

        self.base_run_cfg = dict(base_run_cfg)
        self.model_cls = model_cls
        self.selector = selector or ClaudeAlgoSelector(model=claude_model)
        resolved_ds = resolve_default_dataset_path(dataset_path)
        self.reference_examples = (
            load_jsonl_samples([resolved_ds]) if resolved_ds.is_file() else []
        )
        self.retrieval_mode = retrieval_mode
        self.top_k_examples = int(top_k_examples)
        self.signal_repr = signal_repr
        self.reselect_every_round = bool(reselect_every_round)
        self.exclude_matching_combo = bool(exclude_matching_combo)
        self.exclude_exact_sample = bool(exclude_exact_sample)
        self.signal_device = signal_device

        self.drift_threshold = float(drift_threshold)
        self.drift_reset_mode = reset_mode
        self.drift_detector = SignalDriftDetector(
            threshold=self.drift_threshold,
            reference_examples=self.reference_examples,
            cooldown_rounds=drift_cooldown_rounds,
        )
        self.w_iid_sd: dict[str, torch.Tensor] | None = (
            {k: v.detach().cpu().clone() for k, v in w_iid_sd.items()}
            if w_iid_sd is not None
            else None
        )
        self._best_anchor_sd: dict[str, torch.Tensor] | None = (
            {k: v.detach().cpu().clone() for k, v in w_iid_sd.items()}
            if w_iid_sd is not None
            else None
        )
        self._best_anchor_acc: float = -1.0

        self.strategies: dict[int, Any] = {}
        self.merged_cfgs: dict[int, dict[str, Any]] = {}
        self.client_train_fns: dict[int, Callable[[Message, Context], Message]] = {}
        for entry in ALL12_CATALOG:
            strat, m_cfg = build_algo12_strategy_and_cfg(
                entry,
                self.base_run_cfg,
                seed=seed,
                fraction_train=fraction_train,
                fraction_evaluate=fraction_evaluate,
                reg_window_size=reg_window_size,
                reg_start_round=reg_start_round,
                mgda_server_lr=mgda_server_lr,
            )
            self.strategies[entry.algo_id] = strat
            self.merged_cfgs[entry.algo_id] = m_cfg
            self.client_train_fns[entry.algo_id] = build_client_train_fn_for_algo(
                entry.algo_id, model_cls=model_cls
            )

        self._cached_static_choice: dict[str, Any] | None = None
        self._active_choice: dict[str, Any] | None = None
        self.selection_history: list[dict[str, Any]] = []
        self.llm_calls_made: int = 0
        self.llm_calls_skipped: int = 0
        self.weight_reset_rounds: list[int] = []

    def update_best_anchor(self, test_acc: float, arrays: ArrayRecord) -> None:
        """Update server-stored `w_best_anchor` when validation/test accuracy improves."""
        if float(test_acc) > self._best_anchor_acc:
            self._best_anchor_acc = float(test_acc)
            self._best_anchor_sd = {
                k: v.detach().cpu().clone() for k, v in arrays.to_torch_state_dict().items()
            }

    def _reset_passive_buffers_on_shift(self) -> None:
        """Clear stale cross-round parameter buffers when resetting weights for a brand-new regime."""
        fedcw = self.strategies.get(11)
        if fedcw is not None and hasattr(fedcw, "client_distances"):
            fedcw.client_distances.clear()
        regsim = self.strategies.get(10)
        if regsim is not None and hasattr(regsim, "prev_params"):
            regsim.prev_params.clear()

    def _decide_for_round(self, server_round: int) -> dict[str, Any]:
        if not self.reselect_every_round and self._cached_static_choice is not None:
            self.llm_calls_skipped += 1
            return {
                **self._cached_static_choice,
                "server_round": int(server_round),
                "drift_score": 0.0,
                "drift_triggered": False,
                "drift_reason": "static_cached",
                "llm_called": False,
                "weights_reset_to": "none",
            }

        sig_bundle = extract_live_client_signals_for_run(
            self.base_run_cfg,
            server_round=server_round,
            device=self.signal_device,
        )
        drift_res = self.drift_detector.check_and_update(
            server_round=int(server_round),
            summary=sig_bundle["data_signals_summary"],
            signal_matrix=sig_bundle["data_signals"],
            signal_names=sig_bundle["signal_names"],
        )

        # Gate held: reuse active strategy & keep current weights (0 LLM API calls)
        if not drift_res.triggered and self._active_choice is not None:
            self.llm_calls_skipped += 1
            return {
                **self._active_choice,
                "dataset_name": sig_bundle.get("dataset_name", "cifar10"),
                "num_classes": sig_bundle.get("num_classes", 10),
                "server_round": int(server_round),
                "partition_name": sig_bundle["partition_name"],
                "transform_name": sig_bundle["transform_name"],
                "round_seed": sig_bundle["round_seed"],
                "drift_score": float(drift_res.drift_score),
                "drift_triggered": False,
                "drift_reason": drift_res.reason,
                "llm_called": False,
                "weights_reset_to": "none",
            }

        # Gate triggered (or Round 1 / Gate disabled): invoke Claude API on Server
        is_cifar10 = sig_bundle.get("dataset_name", "cifar10") == "cifar10"
        excl_pt = (
            (sig_bundle["partition_name"], sig_bundle["transform_name"])
            if (self.exclude_matching_combo and is_cifar10)
            else None
        )
        exact_key = (
            f"{sig_bundle['partition_name']}__{sig_bundle['transform_name']}__seed{sig_bundle['round_seed']}"
            if (is_cifar10 and self.exclude_exact_sample)
            else None
        )
        choice = self.selector.select_algorithm(
            reference_examples=self.reference_examples,
            query_X=sig_bundle["data_signals"],
            signal_names=sig_bundle["signal_names"],
            query_X_summary=sig_bundle["data_signals_summary"],
            retrieval_mode=self.retrieval_mode,
            top_k_examples=self.top_k_examples,
            signal_repr=self.signal_repr,
            exclude_sample_key=exact_key,
            exclude_partition_transform=excl_pt,
            metadata={
                "dataset_name": sig_bundle.get("dataset_name", "cifar10"),
                "num_classes": sig_bundle.get("num_classes", 10),
                "server_round": int(server_round),
                "partition_name": sig_bundle["partition_name"],
                "transform_name": sig_bundle["transform_name"],
                "round_seed": sig_bundle["round_seed"],
            },
        )
        self.llm_calls_made += 1
        decision = {
            **choice,
            "dataset_name": sig_bundle.get("dataset_name", "cifar10"),
            "num_classes": sig_bundle.get("num_classes", 10),
            "server_round": int(server_round),
            "partition_name": sig_bundle["partition_name"],
            "transform_name": sig_bundle["transform_name"],
            "round_seed": sig_bundle["round_seed"],
            "drift_score": float(drift_res.drift_score),
            "drift_triggered": bool(drift_res.reason == "drift_exceeded"),
            "drift_reason": drift_res.reason,
            "llm_called": True,
            "weights_reset_to": "none",
        }
        self._active_choice = dict(decision)
        if not self.reselect_every_round:
            self._cached_static_choice = dict(decision)
        return decision

    def _sync_passive_state_after_round(
        self,
        pre_round_sd: dict[str, torch.Tensor],
        replies: list[Message],
        post_round_arrays: ArrayRecord,
    ) -> None:
        """Keep passive state (`current_global_sd`, `FedCW.client_distances`, `RegSimAgg.prev_params`) fresh."""
        valid = [m for m in replies if m.has_content() and not m.has_error()]
        if not valid:
            return

        fedcw = self.strategies.get(11)
        regsim = self.strategies.get(10)
        for msg in valid:
            cid = int(msg.metadata.src_node_id)
            local_sd = msg.content["arrays"].to_torch_state_dict()
            if fedcw is not None and hasattr(fedcw, "client_distances"):
                fedcw.client_distances[cid] = float(
                    state_dict_l2_distance(pre_round_sd, local_sd)
                )
            if regsim is not None and hasattr(regsim, "prev_params"):
                regsim.prev_params[cid] = {
                    k: v.detach().cpu().clone() for k, v in local_sd.items()
                }

        for strat in self.strategies.values():
            if isinstance(strat, StatefulGlobalStrategy):
                strat._cache_arrays(post_round_arrays)

    def run_one_round(
        self,
        *,
        server_round: int,
        arrays: ArrayRecord,
        lr: float,
        grid: LocalFlowerGrid,
        node_states: dict[int, RecordDict],
        task_identity_cls: Any,
    ) -> tuple[ArrayRecord, MetricRecord | None, dict[str, Any]]:
        """Run Pre-round Drift Gate -> optional Claude API + instant `w_iid` reset (0-round lag) -> FL round."""
        decision = self._decide_for_round(server_round)
        algo_id = int(decision["selected_algo_id"])
        strategy = self.strategies[algo_id]
        run_cfg = self.merged_cfgs[algo_id]
        client_train_fn = self.client_train_fns[algo_id]

        # Instant 0-round-lag weight reset BEFORE configure_train() when distribution drift exceeds threshold
        if decision.get("drift_triggered") and int(server_round) > 1:
            if self.drift_reset_mode == "iid_init" and self.w_iid_sd is not None:
                arrays = ArrayRecord({k: v.clone() for k, v in self.w_iid_sd.items()})
                decision["weights_reset_to"] = "w_iid"
                self.weight_reset_rounds.append(int(server_round))
                self._reset_passive_buffers_on_shift()
            elif self.drift_reset_mode == "best_anchor" and self._best_anchor_sd is not None:
                arrays = ArrayRecord({k: v.clone() for k, v in self._best_anchor_sd.items()})
                decision["weights_reset_to"] = "w_best_anchor"
                self.weight_reset_rounds.append(int(server_round))
                self._reset_passive_buffers_on_shift()

        pre_round_sd = {
            k: v.detach().cpu().clone() for k, v in arrays.to_torch_state_dict().items()
        }
        if isinstance(strategy, StatefulGlobalStrategy):
            strategy._cache_arrays(arrays)

        cfg = ConfigRecord({"lr": float(lr), "server-round": int(server_round)})
        task_identity_cls.node_id = 0
        train_msgs = list(strategy.configure_train(server_round, arrays, cfg, grid))

        replies: list[Message] = []
        for msg in train_msgs:
            if "server-round" not in msg.content["config"]:
                msg.content["config"]["server-round"] = int(server_round)
            cid = int(msg.metadata.dst_node_id)
            task_identity_cls.node_id = cid
            ctx = Context(
                run_id=1,
                node_id=cid,
                node_config={
                    "partition-id": cid,
                    "num-partitions": int(run_cfg["num-partitions"]),
                },
                state=node_states[cid],
                run_config=run_cfg,
            )
            replies.append(client_train_fn(msg, ctx))

        task_identity_cls.node_id = 0
        agg_arrays, agg_metrics = strategy.aggregate_train(server_round, replies)
        if agg_arrays is None:
            raise RuntimeError(
                f"Selected strategy #{algo_id} ({decision['selected_algo_name']}) returned None at round {server_round}"
            )

        self._sync_passive_state_after_round(pre_round_sd, replies, agg_arrays)
        self.selection_history.append(decision)
        return agg_arrays, agg_metrics, decision
