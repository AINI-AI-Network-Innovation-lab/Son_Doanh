"""Flower ServerApp for ScaffoldFedEntropy."""

import random

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from common.seed_policies import SEED_POLICIES
from source.strategy import ScaffoldFedEntropy
from source.task import Net, load_centralized_dataset, test
from source.task import get_zero_control_variate

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for ScaffoldFedEntropy ServerApp."""
    fraction_train: float = float(context.run_config.get("fraction-train", 1.0))
    fraction_evaluate: float = float(context.run_config.get("fraction-evaluate", 1.0))
    num_rounds: int = int(context.run_config.get("num-server-rounds", 20))
    lr: float = float(context.run_config.get("learning-rate", 0.01))

    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # Chon ngau nhien 1 seed policy khi khoi tao strategy, ap dung tu dau den cuoi
    p_key = random.choice(list(SEED_POLICIES.keys()))
    policy = SEED_POLICIES[p_key]()
    print(f"[ServerApp - ScaffoldFedEntropy] Selected seed policy: {p_key}")

    initial_server_c = ArrayRecord(get_zero_control_variate(global_model))

    strategy = ScaffoldFedEntropy(
        seed_policy=policy,
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        initial_server_c=initial_server_c,
        server_lr=float(context.run_config.get("server-lr", 1.0)),
        entropy_gamma=float(context.run_config.get("entropy-gamma", 1.0)),
        use_mej_filter=bool(context.run_config.get("use-mej-filter", True)),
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
