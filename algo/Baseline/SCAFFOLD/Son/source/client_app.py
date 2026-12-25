"""Flower ClientApp for FedNova + SCAFFOLD (Son)."""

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
    """Train local model with SCAFFOLD correction and return FedNova update + ``delta_c_k``."""
    model = Net()
    w_cur = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(w_cur)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    w_init = {k: v.clone().to(device) for k, v in w_cur.items()}

    if "control_variate" in context.state.array_records:
        c_k = {
            k: v.to(device)
            for k, v in context.state.array_records["control_variate"]
            .to_torch_state_dict()
            .items()
        }
    else:
        c_k = {k: torch.zeros_like(v, device=device) for k, v in w_init.items()}

    if "control_variate" in msg.content:
        c_global = {
            k: v.to(device)
            for k, v in msg.content["control_variate"].to_torch_state_dict().items()
        }
    else:
        c_global = {k: torch.zeros_like(v, device=device) for k, v in w_init.items()}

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

    train_loss = train_fn(model, trainloader, s_k, lr, device, c_k, c_global)
    a_k = max(float(s_k * lr), 1e-12)

    w_final = model.state_dict()
    d_k, c_k_plus, delta_c_k = {}, {}, {}
    for key in w_final:
        w_f = w_final[key].to(device)
        w_i = w_init[key]
        if w_f.is_floating_point():
            d_k[key] = ((w_f - w_i) / a_k).cpu()
            c_k_new = c_k[key] - c_global[key] + (w_i - w_f) / a_k
            c_k_plus[key] = c_k_new.cpu()
            delta_c_k[key] = (c_k_new - c_k[key]).cpu()
        else:
            d_k[key] = w_f.cpu().clone()
            c_k_plus[key] = torch.zeros_like(w_f).cpu()
            delta_c_k[key] = torch.zeros_like(w_f).cpu()

    context.state.array_records["control_variate"] = ArrayRecord(c_k_plus)
    metrics = {
        "num-examples": len(trainloader.dataset),
        "a_k": float(a_k),
        "train_loss": float(train_loss),
    }
    content = RecordDict(
        {
            "arrays": ArrayRecord(d_k),
            "metrics": MetricRecord(metrics),
            "control_variate": ArrayRecord(delta_c_k),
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
