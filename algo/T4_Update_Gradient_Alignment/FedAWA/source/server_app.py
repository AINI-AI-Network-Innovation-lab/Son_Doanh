"""Flower ServerApp for FedAWA."""

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from common.app_utils import run_server_app, standard_global_evaluate as global_evaluate
from source.strategy import FedAWA

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point for FedAWA ServerApp."""
    strategy = FedAWA(
        awa_lr=float(context.run_config.get("awa-lr", 0.01)),
        awa_steps=int(context.run_config.get("awa-steps", 20)),
        reg_gamma=float(context.run_config.get("reg-gamma", 1.0)),
        fraction_train=float(context.run_config.get("fraction-train", 1.0)),
        fraction_evaluate=float(context.run_config.get("fraction-evaluate", 1.0)),
    )
    run_server_app(grid, context, strategy, evaluate_fn=global_evaluate)
