"""Flower ServerApp for RegSimAgg."""

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from common.app_utils import run_server_app, standard_global_evaluate as global_evaluate
from source.strategy import RegSimAgg

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point for RegSimAgg ServerApp."""
    strategy = RegSimAgg(
        window_size=context.run_config.get("window-size"),
        reg_start_round=int(context.run_config.get("reg-start-round", 10)),
        reg_eps=float(context.run_config.get("reg-eps", 1e-5)),
        seed=int(context.run_config.get("seed", 42)),
        fraction_train=float(context.run_config.get("fraction-train", 1.0)),
        fraction_evaluate=float(context.run_config.get("fraction-evaluate", 1.0)),
    )
    run_server_app(grid, context, strategy, evaluate_fn=global_evaluate)
