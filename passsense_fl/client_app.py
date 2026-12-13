"""Flower ClientApp for one local password partition."""

from __future__ import annotations

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.client import ClientApp

from .settings import resolve_run_config, select_device
from .task import load_client_loader, local_train, make_model


app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train locally and return only model parameters plus aggregate metrics."""
    config = resolve_run_config(context.run_config)
    model = make_model(config)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = select_device(config["client-use-gpu"])
    model.to(device)
    loader = load_client_loader(
        str(config["data-root"]),
        int(context.node_config["partition-id"]),
        int(config["batch-size"]),
        shuffle=True,
    )
    metrics = local_train(
        model,
        loader,
        int(config["local-epochs"]),
        float(msg.content["config"]["learning-rate"]),
        device,
    )
    return Message(
        content=RecordDict({
            "arrays": ArrayRecord(model.state_dict()),
            "metrics": MetricRecord({
                "train_loss": metrics.loss,
                "num-examples": len(loader.dataset),
            }),
        }),
        reply_to=msg,
    )
