"""Flower ServerApp for FedCW."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from source.strategy import FedCW
from source.task import Net, get_device, load_centralized_dataset, test

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point for FedCW ServerApp."""
    num_rounds: int = context.run_config.get("num-server-rounds", 20)
    fraction_train: float = context.run_config.get("fraction-train", 1.0)
    fraction_evaluate: float = context.run_config.get("fraction-evaluate", 1.0)
    lr: float = context.run_config.get("learning-rate", 0.01)
    alpha_init: float = float(context.run_config.get("alpha-init", 1.0))
    decay_lambda: float = float(context.run_config.get("decay-lambda", 0.05))
    min_clients: int = int(context.run_config.get("min-clients", 2))
    beta: float = float(context.run_config.get("beta", 1.0))

    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    strategy = FedCW(
        alpha_init=alpha_init,
        decay_lambda=decay_lambda,
        min_clients=min_clients,
        beta=beta,
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    if context.run_config.get("save-model", False):
        torch.save(result.arrays.to_torch_state_dict(), "final_model.pt")


def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """Evaluate global model on centralized CIFAR-10 test dataset."""
    del server_round
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = get_device()
    testloader = load_centralized_dataset()
    test_loss, test_acc = test(model, testloader, device)
    return MetricRecord({"accuracy": float(test_acc), "loss": float(test_loss)})
