"""Flower ServerApp for FedAAW."""

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from common.app_utils import run_server_app, standard_global_evaluate as global_evaluate
from source.strategy import FedAAW

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point for FedAAW ServerApp."""
    strategy = FedAAW(
        beta=float(context.run_config.get("aaw-beta", 0.01)),
        gamma=float(context.run_config.get("aaw-gamma", 1.0)),
        eps=float(context.run_config.get("aaw-eps", 1e-8)),
        fraction_train=float(context.run_config.get("fraction-train", 1.0)),
        fraction_evaluate=float(context.run_config.get("fraction-evaluate", 1.0)),
    )
    run_server_app(grid, context, strategy, evaluate_fn=global_evaluate)
