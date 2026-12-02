"""Flower ClientApp for FedLA (Label-Aware Aggregation)."""

from flwr.app import Context, Message
from flwr.clientapp import ClientApp

from common.app_utils import standard_client_evaluate, standard_client_train
from source.task import compute_label_counts

app = ClientApp()


def _label_counts_signal(model, trainloader, train_labels, context: Context, device) -> dict:
    """Compute per-label sample counts S(c_i, l_j) on client data."""
    del model, trainloader, device
    num_classes = int(context.run_config.get("num-classes", 10))
    counts = compute_label_counts(train_labels, num_classes=num_classes)
    return {"label_counts": [int(c) for c in counts]}


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Run local training and send per-label sample counts S(c_i, l_j)."""
    return standard_client_train(msg, context, signal_fn=_label_counts_signal)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate global model on local validation split."""
    return standard_client_evaluate(msg, context)
