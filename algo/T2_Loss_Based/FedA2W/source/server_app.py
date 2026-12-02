"""Flower ServerApp for FedA2W."""

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from common.app_utils import run_server_app, standard_global_evaluate as global_evaluate
from source.strategy import FedA2W

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point for FedA2W ServerApp."""
    strategy = FedA2W(
        push_factor=float(context.run_config.get("push-factor", 1.0)),
        skew_threshold=float(context.run_config.get("skew-threshold", 1.0)),
        fraction_train=float(context.run_config.get("fraction-train", 1.0)),
        fraction_evaluate=float(context.run_config.get("fraction-evaluate", 1.0)),
    )
    run_server_app(grid, context, strategy, evaluate_fn=global_evaluate)
