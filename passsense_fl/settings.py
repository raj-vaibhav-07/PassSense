"""Resolve Flower run settings for CLI and programmatic simulations."""

from __future__ import annotations

import os
from typing import Any


DEFAULT_RUN_CONFIG: dict[str, Any] = {
    "num-server-rounds": 10,
    "local-epochs": 1,
    "batch-size": 256,
    "learning-rate": 0.001,
    "embedding-dim": 64,
    "hidden-dim": 256,
    "num-layers": 2,
    "dropout": 0.2,
    "seed": 42,
    "data-root": "private_data",
    # Keep the server on CPU. Client GPU use is opt-in: one GPU is assigned to one
    # simulated client at a time, preventing five workers from exhausting VRAM.
    "client-use-gpu": False,
    "server-use-gpu": False,
}


def resolve_run_config(run_config: Any) -> dict[str, Any]:
    """Merge Flower settings, environment overrides, and safe project defaults."""
    resolved = dict(DEFAULT_RUN_CONFIG)
    for key, default in DEFAULT_RUN_CONFIG.items():
        value = run_config.get(key) if hasattr(run_config, "get") else None
        if value is None:
            value = os.getenv(f"PASSENSE_{key.upper().replace('-', '_')}")
        if value is None:
            continue
        if isinstance(default, bool):
            resolved[key] = str(value).lower() in {"1", "true", "yes"}
        elif isinstance(default, int):
            resolved[key] = int(value)
        elif isinstance(default, float):
            resolved[key] = float(value)
        else:
            resolved[key] = str(value)
    return resolved


def select_device(use_gpu: bool):
    """Use CUDA only when explicitly requested and actually available."""
    import torch

    return torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
