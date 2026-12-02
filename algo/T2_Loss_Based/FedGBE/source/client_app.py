"""Flower ClientApp for FedGBE (Generalization Bound Estimation)."""

from flwr.app import Context, Message
from flwr.clientapp import ClientApp

from common.app_utils import standard_client_evaluate, standard_client_train
from source.task import compute_bound_disagreement, evaluate_per_sample_jsd_losses

app = ClientApp()


def _gbe_signal(model, trainloader, train_labels, context: Context, device) -> dict:
    """Estimate Hellinger generalization bound disagreement eta_j on global model."""
    del train_labels
    per_sample_losses = evaluate_per_sample_jsd_losses(model, trainloader, device)
    eta_j, var_l2 = compute_bound_disagreement(
        per_sample_losses,
        hellinger_eps=float(context.run_config.get("hellinger-eps", 0.2)),
        num_delta_points=int(context.run_config.get("num-delta-points", 10)),
        bound_m=float(context.run_config.get("loss-bound-m", 1.0)),
    )
    return {"bound_disagreement": float(eta_j), "loss_l2_var": float(var_l2)}


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Estimate bound disagreement eta_j on global model, then train locally."""
    return standard_client_train(msg, context, signal_fn=_gbe_signal)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate global model on local validation split."""
    return standard_client_evaluate(msg, context)
