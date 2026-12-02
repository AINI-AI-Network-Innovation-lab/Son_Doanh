"""Flower ClientApp for FedImp (Federated Impurity Weighting)."""

from flwr.app import Context, Message
from flwr.clientapp import ClientApp

from common.app_utils import standard_client_evaluate, standard_client_train
from source.task import compute_label_distribution, compute_shannon_entropy

app = ClientApp()


def _entropy_signal(model, trainloader, train_labels, context: Context, device) -> dict:
    """Compute Eq. (5) normalized Shannon entropy S_i in [0, 1] of local labels."""
    del model, trainloader, device
    num_classes = int(context.run_config.get("num-classes", 10))
    dist = compute_label_distribution(train_labels, num_classes=num_classes)
    return {"label_entropy": float(compute_shannon_entropy(dist, normalize=True))}


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Run local training and return model updates with normalized label entropy S_i."""
    return standard_client_train(msg, context, signal_fn=_entropy_signal)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate global model on local validation split."""
    return standard_client_evaluate(msg, context)
