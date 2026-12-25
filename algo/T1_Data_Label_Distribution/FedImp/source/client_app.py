"""Flower ClientApp for FedImp."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from source.task import Net, load_data
from source.task import test as test_fn
from source.task import train as train_fn
from source.task import compute_label_distribution, compute_shannon_entropy

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train local model synchronized by ``data_seed``."""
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
    trainloader, _, train_labels = load_data(
        partition_id,
        num_partitions,
        batch_size,
        data_seed,
        enable_random_transform=enable_random_transform,
    )

    num_classes = int(context.run_config.get("num-classes", 10))
    dist = compute_label_distribution(train_labels, num_classes=num_classes)
    label_entropy = float(compute_shannon_entropy(dist, normalize=True))

    train_loss = train_fn(
        model,
        trainloader,
        int(context.run_config["local-epochs"]),
        float(msg.content["config"]["lr"]),
        device,
    )

    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": float(train_loss),
        "num-examples": len(trainloader.dataset),
        "label_entropy": label_entropy,
    }
    content = RecordDict({"arrays": model_record, "metrics": MetricRecord(metrics)})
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
