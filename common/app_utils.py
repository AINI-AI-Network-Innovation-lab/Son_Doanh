"""Shared Flower ClientApp and ServerApp lifecycle helpers."""

from typing import Any, Callable, Optional

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid

from common.data import load_cifar10_centralized, load_cifar10_partition
from common.dynamic_data import (
    get_dataset_num_classes,
    load_dynamic_cifar10_partition,
    normalize_dataset_name,
)
from common.models import SimpleCNN, get_model_class
from common.training import get_device, test_model, train_ce

SignalFn = Callable[
    [torch.nn.Module, Any, list[int], Context, torch.device], dict[str, Any]
]


def _resolve_model_cls(
    context: Context, fallback: Any = SimpleCNN
) -> Any:
    ds_name = normalize_dataset_name(str(context.run_config.get("dataset-name", "cifar10")))
    num_classes = int(context.run_config.get("num-classes", get_dataset_num_classes(ds_name)))
    model_name = context.run_config.get("model-name")
    if model_name:
        return get_model_class(str(model_name), num_classes=num_classes)
    if num_classes != 10 and isinstance(fallback, type):
        return lambda: fallback(num_classes=num_classes)
    return fallback


def _load_client_loaders(
    msg: Message,
    context: Context,
    augment: bool,
):
    """Load either per-round dynamic or static CIFAR-10 / CIFAR-100 loaders based on run_config."""
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    alpha = context.run_config.get("dataset-alpha", 0.5)
    seed = context.run_config.get("seed", 42)
    cifar_stats = bool(context.run_config.get("cifar-stats", augment))
    dataset_name = normalize_dataset_name(str(context.run_config.get("dataset-name", "cifar10")))

    if bool(context.run_config.get("dynamic-partition", False)):
        server_round = int(msg.content["config"].get("server-round", 1))
        schedule_mode = str(context.run_config.get("dynamic-schedule-mode", "random"))
        phase_len = int(context.run_config.get("dynamic-phase-len", 5))
        trainloader, valloader, train_labels, _ = load_dynamic_cifar10_partition(
            partition_id=partition_id,
            num_partitions=num_partitions,
            batch_size=batch_size,
            server_round=server_round,
            base_seed=seed,
            schedule_mode=schedule_mode,
            alpha=alpha,
            augment=augment,
            cifar_stats=cifar_stats,
            dataset_name=dataset_name,
            phase_len=phase_len,
        )
        return trainloader, valloader, train_labels

    return load_cifar10_partition(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha,
        seed=seed,
        augment=augment,
        cifar_stats=cifar_stats,
        dataset_name=dataset_name,
    )


def standard_client_train(
    msg: Message,
    context: Context,
    model_cls: type[torch.nn.Module] = SimpleCNN,
    signal_fn: Optional[SignalFn] = None,
) -> Message:
    """Run standard CIFAR-10 local SGD training with optional pre-SGD client signal hook."""
    resolved_cls = _resolve_model_cls(context, fallback=model_cls)
    model = resolved_cls()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = get_device()

    augment = bool(context.run_config.get("data-augment", False))
    weight_decay = float(context.run_config.get("weight-decay", 0.0))
    trainloader, _, train_labels = _load_client_loaders(msg, context, augment=augment)

    extra_metrics = (
        signal_fn(model, trainloader, train_labels, context, device)
        if signal_fn is not None
        else {}
    )

    train_loss = train_ce(
        model=model,
        trainloader=trainloader,
        epochs=context.run_config["local-epochs"],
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
    content = RecordDict(
        {"arrays": ArrayRecord(model.state_dict()), "metrics": metrics}
    )
    return Message(content=content, reply_to=msg)


def standard_client_evaluate(
    msg: Message,
    context: Context,
    model_cls: type[torch.nn.Module] = SimpleCNN,
) -> Message:
    """Evaluate received global model on client's local CIFAR-10 validation split."""
    resolved_cls = _resolve_model_cls(context, fallback=model_cls)
    model = resolved_cls()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = get_device()

    _, valloader, _ = _load_client_loaders(msg, context, augment=False)

    eval_loss, eval_acc = test_model(model, valloader, device)
    metrics = MetricRecord(
        {
            "eval_loss": float(eval_loss),
            "eval_acc": float(eval_acc),
            "num-examples": len(valloader.dataset),
        }
    )
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)


def standard_global_evaluate(
    server_round: int,
    arrays: ArrayRecord,
    model_cls: type[torch.nn.Module] = SimpleCNN,
    batch_size: int = 128,
) -> MetricRecord:
    """Evaluate global model on the centralized CIFAR-10 test set."""
    del server_round
    model = model_cls()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = get_device()
    testloader = load_cifar10_centralized(batch_size=batch_size)
    test_loss, test_acc = test_model(model, testloader, device)
    return MetricRecord({"accuracy": float(test_acc), "loss": float(test_loss)})


def run_server_app(
    grid: Grid,
    context: Context,
    strategy,
    model_cls: type[torch.nn.Module] = SimpleCNN,
    evaluate_fn: Callable[[int, ArrayRecord], MetricRecord] = standard_global_evaluate,
) -> None:
    """Execute ``strategy.start`` with standard Flower run configuration."""
    num_rounds = int(context.run_config.get("num-server-rounds", 20))
    lr = float(context.run_config.get("learning-rate", 0.01))

    arrays = ArrayRecord(model_cls().state_dict())
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=evaluate_fn,
    )
    if context.run_config.get("save-model", False):
        torch.save(result.arrays.to_torch_state_dict(), "final_model.pt")
