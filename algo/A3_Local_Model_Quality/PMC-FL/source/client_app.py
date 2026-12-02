"""Flower ClientApp stub for PMC-FL.

TODO:
    Tính các tiêu chí cục bộ (dataset size DS, label diversity LD, model divergence MW...) và gửi lên server.
"""

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from source.task import Net, get_device, load_data, test, train as train_fn

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Run local training and return updated model weights + client signals."""
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = get_device()

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    alpha = context.run_config.get("dataset-alpha", 0.5)
    seed = context.run_config.get("seed", 42)
    trainloader, _, _train_labels = load_data(
        partition_id, num_partitions, batch_size, alpha=alpha, seed=seed
    )

    train_loss = train_fn(
        model=model,
        trainloader=trainloader,
        epochs=context.run_config["local-epochs"],
        lr=float(msg.content["config"]["lr"]),
        device=device,
    )

    metrics = MetricRecord(
        {"train_loss": float(train_loss), "num-examples": len(trainloader.dataset)}
    )
    content = RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate global model on local validation split."""
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = get_device()

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    alpha = context.run_config.get("dataset-alpha", 0.5)
    seed = context.run_config.get("seed", 42)
    _, valloader, _ = load_data(
        partition_id, num_partitions, batch_size, alpha=alpha, seed=seed
    )

    eval_loss, eval_acc = test(model, valloader, device)
    metrics = MetricRecord(
        {
            "eval_loss": float(eval_loss),
            "eval_acc": float(eval_acc),
            "num-examples": len(valloader.dataset),
        }
    )
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)
