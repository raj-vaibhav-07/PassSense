"""Flower ServerApp coordinating five-client non-private FedAvg."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.server import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.serverapp.strategy.strategy_utils import (
    aggregate_arrayrecords,
)

from .checkpoints import checkpoint_payload
from .settings import resolve_run_config, select_device
from .task import global_evaluate, load_global_validation_loader, make_model


app = ServerApp()


class CompleteRoundFedAvg(FedAvg):
    """FedAvg that refuses to aggregate a partial five-client round.

    This project is a controlled comparison between five synthetic clients.  A
    partial round changes the experiment, so continuing with whichever clients
    happened to reply would make the saved model and metrics misleading.
    """

    def __init__(self, *, expected_train_nodes: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.expected_train_nodes = expected_train_nodes

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Aggregate only after every expected client returned a valid update."""
        valid_replies, error_replies = self._check_and_log_replies(
            list(replies), is_train=True
        )
        if len(valid_replies) != self.expected_train_nodes or error_replies:
            raise RuntimeError(
                "Federated round "
                f"{server_round} is incomplete: expected "
                f"{self.expected_train_nodes} successful client updates, received "
                f"{len(valid_replies)} successful updates and {len(error_replies)} failures. "
                "No federated checkpoint will be exported."
            )

        contents = [message.content for message in valid_replies]
        return (
            aggregate_arrayrecords(contents, self.weighted_by_key),
            self.train_metrics_aggr_fn(contents, self.weighted_by_key),
        )


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Run FedAvg and save aggregate-safe model artifacts and validation metrics."""
    config = resolve_run_config(context.run_config)
    model = make_model(config)
    initial_arrays = ArrayRecord(model.state_dict())
    device = select_device(config["server-use-gpu"])
    validation_loader = load_global_validation_loader(
        str(config["data-root"]), int(config["batch-size"])
    )

    def evaluate_global(_server_round: int, arrays: ArrayRecord) -> MetricRecord:
        """Evaluate a global checkpoint; Flower supplies the current round first."""
        model.load_state_dict(arrays.to_torch_state_dict())
        model.to(device)
        metrics = global_evaluate(model, validation_loader, device)
        return MetricRecord({"val_loss": metrics.loss, "num-examples": len(validation_loader.dataset)})

    expected_clients = 5
    strategy = CompleteRoundFedAvg(
        expected_train_nodes=expected_clients,
        fraction_train=1.0,
        fraction_evaluate=0.0,
        min_train_nodes=expected_clients,
        min_available_nodes=expected_clients,
    )
    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord({"learning-rate": float(config["learning-rate"])}),
        num_rounds=int(config["num-server-rounds"]),
        evaluate_fn=evaluate_global,
    )
    expected_rounds = set(range(1, int(config["num-server-rounds"]) + 1))
    completed_rounds = set(result.train_metrics_clientapp)
    if completed_rounds != expected_rounds:
        raise RuntimeError(
            "Federated run did not finish every requested round; refusing to export a checkpoint. "
            f"Expected rounds {sorted(expected_rounds)}, received {sorted(completed_rounds)}."
        )

    output_dir = Path("artifacts/federated")
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_history = []
    for round_number in sorted(completed_rounds):
        train_metrics = result.train_metrics_clientapp[round_number]
        validation_metrics = result.evaluate_metrics_serverapp[round_number]
        metric_history.append(
            {
                "round": round_number,
                "train_loss": float(train_metrics["train_loss"]),
                "val_loss": float(validation_metrics["val_loss"]),
            }
        )
    torch.save(
        checkpoint_payload(result.arrays.to_torch_state_dict(), model, training_mode="federated"),
        output_dir / "final.pt",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metric_history, indent=2), encoding="utf-8"
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "rounds": int(config["num-server-rounds"]),
                "clients": expected_clients,
                "successful_rounds": sorted(completed_rounds),
                "metrics_file": "metrics.json",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
