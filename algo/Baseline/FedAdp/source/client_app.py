"""Flower ClientApp for FedAdp."""

import random

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from source.task import Net, load_data
from source.task import test as test_fn
from source.task import train as train_fn

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train local model and return parameter delta ``w_final - w_init`` for FedAdp."""
    model = Net()
    w_cur = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(w_cur)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    w_init = {k: v.clone() for k, v in w_cur.items()}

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

    lr = float(msg.content["config"]["lr"])
    local_epochs = int(context.run_config["local-epochs"])
    max_steps = len(trainloader) * local_epochs
    if context.run_config.get("random-steps", False):
        min_ratio = float(context.run_config.get("min-steps-ratio", 0.2))
        s_k = random.randint(max(1, int(max_steps * min_ratio)), max_steps)
    else:
        s_k = max_steps

    train_loss = train_fn(model, trainloader, s_k, lr, device, local_epochs)
    w_final = model.state_dict()
    delta_w = {k: w_final[k].cpu() - w_init[k].cpu() for k in w_final}

    metrics = {
        "train_loss": float(train_loss),
        "lr": float(lr),
        "num-examples": len(trainloader.dataset),
    }
    content = RecordDict(
        {"arrays": ArrayRecord(delta_w), "metrics": MetricRecord(metrics)}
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
