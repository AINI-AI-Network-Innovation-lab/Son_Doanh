"""Flower ServerApp for FedAWARE."""

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from common.app_utils import run_server_app, standard_global_evaluate as global_evaluate
from source.strategy import FedAWARE

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point for FedAWARE ServerApp."""
    strategy = FedAWARE(
        momentum_alpha=float(context.run_config.get("momentum-alpha", 0.5)),
        server_lr=float(context.run_config.get("server-lr", 1.0)),
        frank_wolfe_iters=int(context.run_config.get("frank-wolfe-iters", 20)),
        fraction_train=float(context.run_config.get("fraction-train", 1.0)),
        fraction_evaluate=float(context.run_config.get("fraction-evaluate", 1.0)),
    )
    run_server_app(grid, context, strategy, evaluate_fn=global_evaluate)
