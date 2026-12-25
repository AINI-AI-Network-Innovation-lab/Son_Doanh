"""Flower ClientApp for FedNova + MOON (Son)."""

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
    """Train local model with MOON contrastive loss and return FedNova normalized update ``d_k``."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prev_model = None
    if "prev_model" in context.state.array_records:
        prev_model = Net()
        prev_model.load_state_dict(
            context.state.array_records["prev_model"].to_torch_state_dict()
        )
        prev_model.to(device)

    model = Net()
    w_cur = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(w_cur)
    model.to(device)

    global_model = Net()
    global_model.load_state_dict(w_cur)
    global_model.to(device)
    global_model.eval()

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

    train_loss = train_fn(
        model=model,
        trainloader=trainloader,
        global_model=global_model,
        prev_model=prev_model,
        s_k=s_k,
        lr=lr,
        device=device,
        mu=float(context.run_config.get("mu", 1.0)),
        temperature=float(context.run_config.get("temperature", 0.5)),
        epochs=local_epochs,
    )

    a_k = max(float(s_k * lr), 1e-12)
    w_final = model.state_dict()
    w_init = global_model.state_dict()
    d_k = {
        k: ((w_final[k].to(device) - w_init[k]) / a_k).cpu()
        if w_final[k].is_floating_point()
        else w_final[k].cpu().clone()
        for k in w_final
    }
    context.state.array_records["prev_model"] = ArrayRecord(w_final)

    metrics = {
        "num-examples": len(trainloader.dataset),
        "train_loss": float(train_loss),
        "a_k": float(a_k),
    }
    return Message(
        content=RecordDict({"arrays": ArrayRecord(d_k), "metrics": MetricRecord(metrics)}),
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
