"""Flower ClientApp for FedAAW (Adaptive Aggregation Weights)."""

from flwr.app import Context, Message
from flwr.clientapp import ClientApp

from common.app_utils import standard_client_evaluate, standard_client_train
from source.task import compute_full_batch_grad_norm_sq

app = ClientApp()


def _grad_norm_signal(model, trainloader, train_labels, context: Context, device) -> dict:
    """Alg. 1 line 9: compute ||grad F_k(w_{t,0}^k)||^2 BEFORE local SGD steps."""
    del train_labels, context
    return {"grad_norm_sq": float(compute_full_batch_grad_norm_sq(model, trainloader, device))}


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Compute pre-update full-batch gradient norm ||grad F_k(w_t)||^2, then run local SGD."""
    return standard_client_train(msg, context, signal_fn=_grad_norm_signal)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate global model on local validation split."""
    return standard_client_evaluate(msg, context)
