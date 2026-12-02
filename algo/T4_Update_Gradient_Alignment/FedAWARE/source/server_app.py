"""Flower ServerApp for FedAWARE."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from source.strategy import FedAWARE
from source.task import Net, get_device, load_centralized_dataset, test

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point for FedAWARE ServerApp."""
    num_rounds: int = context.run_config.get("num-server-rounds", 20)
    fraction_train: float = context.run_config.get("fraction-train", 1.0)
    fraction_evaluate: float = context.run_config.get("fraction-evaluate", 1.0)
    lr: float = context.run_config.get("learning-rate", 0.01)
    momentum_alpha: float = float(context.run_config.get("momentum-alpha", 0.5))
    server_lr: float = float(context.run_config.get("server-lr", 1.0))
    frank_wolfe_iters: int = int(context.run_config.get("frank-wolfe-iters", 20))

    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    strategy = FedAWARE(
        momentum_alpha=momentum_alpha,
        server_lr=server_lr,
        frank_wolfe_iters=frank_wolfe_iters,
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
