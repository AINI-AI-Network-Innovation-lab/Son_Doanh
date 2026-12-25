"""Flower ServerApp for FedAWARE."""

import random

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from common.seed_policies import SEED_POLICIES
from source.strategy import FedAWARE
from source.task import Net, load_centralized_dataset, test

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for FedAWARE ServerApp."""
    fraction_train: float = float(context.run_config.get("fraction-train", 1.0))
    fraction_evaluate: float = float(context.run_config.get("fraction-evaluate", 1.0))
    num_rounds: int = int(context.run_config.get("num-server-rounds", 20))
    lr: float = float(context.run_config.get("learning-rate", 0.01))

    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # Chon ngau nhien 1 seed policy khi khoi tao strategy, ap dung tu dau den cuoi
    p_key = random.choice(list(SEED_POLICIES.keys()))
    policy = SEED_POLICIES[p_key]()
    print(f"[ServerApp - FedAWARE] Selected seed policy: {p_key}")

    strategy = FedAWARE(
        seed_policy=policy,
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        momentum_alpha=float(context.run_config.get("momentum-alpha", 0.5)),
        server_lr=float(context.run_config.get("server-lr", 1.0)),
        frank_wolfe_iters=int(context.run_config.get("frank-wolfe-iters", 20)),
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    if context.run_config.get("save-model", False):
        print("\nSaving final model to disk...")
        torch.save(result.arrays.to_torch_state_dict(), "final_model.pt")


def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """Evaluate global model on centralized CIFAR-10 test set."""
    del server_round
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_dataloader = load_centralized_dataset()
    test_loss, test_acc = test(model, test_dataloader, device)
    return MetricRecord({"accuracy": float(test_acc), "loss": float(test_loss)})
