"""Flower ClientApp for MOON + FedDisco."""

import copy

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from source.task import Net, compute_discrepancy, load_data
from source.task import test as test_fn
from source.task import train as train_fn

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train local model with MOON contrastive loss and report label discrepancy."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    global_sd = msg.content["arrays"].to_torch_state_dict()

    model = Net()
    model.load_state_dict(global_sd)
    global_model = copy.deepcopy(model)

    prev_model = Net()
    if "prev_arrays" in context.state.array_records:
        prev_model.load_state_dict(
            context.state.array_records["prev_arrays"].to_torch_state_dict()
        )
    else:
        prev_model.load_state_dict(global_sd)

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
    discrepancy = compute_discrepancy(
        train_labels, num_classes=int(context.run_config.get("num-classes", 10))
    )

    train_loss = train_fn(
        net=model,
        global_net=global_model,
        prev_net=prev_model,
        trainloader=trainloader,
        epochs=int(context.run_config["local-epochs"]),
        lr=float(msg.content["config"]["lr"]),
        device=device,
        moon_mu=float(msg.content["config"].get("moon-mu", 1.0)),
        temperature=float(msg.content["config"].get("temperature", 0.5)),
    )

    updated_record = ArrayRecord(model.state_dict())
    context.state.array_records["prev_arrays"] = updated_record
    metrics = {
        "train_loss": float(train_loss),
        "num-examples": len(trainloader.dataset),
        "discrepancy": float(discrepancy),
    }
    return Message(
        content=RecordDict({"arrays": updated_record, "metrics": MetricRecord(metrics)}),
        reply_to=msg,
    )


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
