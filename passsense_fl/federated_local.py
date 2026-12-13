"""Run the five-client Flower simulation using the already-active Python environment.

Unlike ``flwr run``, this does not create a separate Flower application runtime, so a
local smoke test does not re-download PyTorch and CUDA packages.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from flwr.simulation import run_simulation

from .client_app import app as client_app
from .server_app import app as server_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PassSense five-client Flower simulation locally")
    parser.add_argument("--data-root", type=Path, default=Path("private_data"))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--client-use-gpu",
        action="store_true",
        help="Schedule one simulated client at a time on the available GPU",
    )
    args = parser.parse_args()
    if not args.data_root.is_dir():
        raise ValueError("The prepared data directory does not exist")
    if args.rounds < 1 or args.local_epochs < 1 or args.batch_size < 1:
        raise ValueError("rounds, local epochs, and batch size must be positive")

    # Client workers inherit these settings. GPU-enabled simulations reserve one GPU
    # per client actor, causing a single-GPU machine to schedule clients sequentially.
    os.environ["PASSENSE_DATA_ROOT"] = str(args.data_root.resolve())
    os.environ["PASSENSE_NUM_SERVER_ROUNDS"] = str(args.rounds)
    os.environ["PASSENSE_LOCAL_EPOCHS"] = str(args.local_epochs)
    os.environ["PASSENSE_BATCH_SIZE"] = str(args.batch_size)
    os.environ["PASSENSE_LEARNING_RATE"] = str(args.learning_rate)
    os.environ["PASSENSE_CLIENT_USE_GPU"] = str(args.client_use_gpu).lower()
    os.environ["PASSENSE_SERVER_USE_GPU"] = "false"

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=5,
        backend_name="ray",
        backend_config={
            "client_resources": {"num_cpus": 1, "num_gpus": 1.0 if args.client_use_gpu else 0.0}
        },
    )


if __name__ == "__main__":
    main()
