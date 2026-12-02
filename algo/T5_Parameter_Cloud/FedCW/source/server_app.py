"""Flower ServerApp for FedCW."""

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from common.app_utils import run_server_app, standard_global_evaluate as global_evaluate
from source.strategy import FedCW

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point for FedCW ServerApp."""
    strategy = FedCW(
        alpha_init=float(context.run_config.get("alpha-init", 1.0)),
        decay_lambda=float(context.run_config.get("decay-lambda", 0.05)),
        min_clients=int(context.run_config.get("min-clients", 2)),
        beta=float(context.run_config.get("beta", 1.0)),
        fraction_train=float(context.run_config.get("fraction-train", 1.0)),
        fraction_evaluate=float(context.run_config.get("fraction-evaluate", 1.0)),
    )
    run_server_app(grid, context, strategy, evaluate_fn=global_evaluate)
