"""Flower ClientApp for ShapFed-WA."""

from flwr.app import Context, Message
from flwr.clientapp import ClientApp

from common.app_utils import standard_client_evaluate, standard_client_train

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Run local training and return updated model weights."""
    return standard_client_train(msg, context)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate global model on local validation split."""
    return standard_client_evaluate(msg, context)
