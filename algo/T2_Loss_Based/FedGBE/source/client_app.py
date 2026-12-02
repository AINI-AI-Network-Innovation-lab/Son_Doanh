"""Flower ClientApp for FedGBE (Generalization Bound Estimation)."""

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from source.task import (
    Net,
    compute_bound_disagreement,
    evaluate_per_sample_jsd_losses,
    get_device,
    load_data,
    test,
    train as train_fn,
)

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Estimate bound disagreement eta_j on global model, then train locally."""
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = get_device()

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    alpha = context.run_config.get("dataset-alpha", 0.5)
    seed = context.run_config.get("seed", 42)
    hellinger_eps = float(context.run_config.get("hellinger-eps", 0.2))
    num_delta_points = int(context.run_config.get("num-delta-points", 10))
    bound_m = float(context.run_config.get("loss-bound-m", 1.0))

    trainloader, _, _ = load_data(
        partition_id, num_partitions, batch_size, alpha=alpha, seed=seed
    )

    per_sample_losses = evaluate_per_sample_jsd_losses(model, trainloader, device)
    eta_j, var_l2 = compute_bound_disagreement(
        per_sample_losses,
        hellinger_eps=hellinger_eps,
        num_delta_points=num_delta_points,
        bound_m=bound_m,
    )

    train_loss = train_fn(
        model=model,
        trainloader=trainloader,
        epochs=context.run_config["local-epochs"],
        lr=float(msg.content["config"]["lr"]),
        device=device,
    )

    metrics = MetricRecord(
        {
            "train_loss": float(train_loss),
            "num-examples": len(trainloader.dataset),
            "bound_disagreement": float(eta_j),
            "loss_l2_var": float(var_l2),
        }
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
