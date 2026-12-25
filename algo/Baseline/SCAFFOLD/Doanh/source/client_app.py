"""Flower ClientApp for SCAFFOLD + FedEntropy (Doanh)."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from source.task import (
    Net,
    compute_shannon_entropy,
    get_zero_control_variate,
    load_data,
)
from source.task import test as test_fn
from source.task import train as train_fn

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train local model with SCAFFOLD control variates and report soft labels."""
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    server_c = msg.content["server_c"].to_torch_state_dict()
    if "client_c" in context.state.array_records:
        client_c = context.state.array_records["client_c"].to_torch_state_dict()
    else:
        client_c = get_zero_control_variate(model)

    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    batch_size = int(context.run_config["batch-size"])
    data_seed = int(msg.content["config"]["data_seed"])
    enable_random_transform = bool(
        context.run_config.get("enable-random-transform", False)
    )
    trainloader, _, _ = load_data(
        partition_id,
        num_partitions,
        batch_size,
        data_seed,
        enable_random_transform=enable_random_transform,
    )

    train_loss, new_client_c, delta_c, avg_soft_labels = train_fn(
        net=model,
        trainloader=trainloader,
        epochs=int(context.run_config["local-epochs"]),
        lr=float(msg.content["config"]["lr"]),
        device=device,
        server_c=server_c,
        client_c=client_c,
    )
    context.state.array_records["client_c"] = ArrayRecord(new_client_c)

    metrics = {
        "train_loss": float(train_loss),
        "num-examples": len(trainloader.dataset),
        "soft_labels": avg_soft_labels,
        "local_entropy": float(compute_shannon_entropy(avg_soft_labels)),
    }
    content = RecordDict(
        {
            "arrays": ArrayRecord(model.state_dict()),
            "delta_c": ArrayRecord(delta_c),
            "metrics": MetricRecord(metrics),
        }
    )
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate global model on local validation split."""
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    batch_size = int(context.run_config["batch-size"])
    data_seed = int(msg.content["config"]["data_seed"])
    enable_random_transform = bool(
        context.run_config.get("enable-random-transform", False)
    )
    _, valloader, _ = load_data(
        partition_id,
        num_partitions,
        batch_size,
        data_seed,
        enable_random_transform=enable_random_transform,
    )

    eval_loss, eval_acc = test_fn(model, valloader, device)
    metrics = {
        "eval_loss": float(eval_loss),
        "eval_acc": float(eval_acc),
        "num-examples": len(valloader.dataset),
    }
    return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=msg)
