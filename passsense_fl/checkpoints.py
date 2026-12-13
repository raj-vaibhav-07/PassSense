"""Portable, self-describing checkpoints for trusted PassSense model artifacts."""

from __future__ import annotations

from typing import Mapping

import torch

from .model import CharacterLSTM


def model_config(model: CharacterLSTM) -> dict[str, int | float]:
    return {
        "vocab_size": model.vocab_size,
        "pad_id": model.pad_id,
        "embedding_dim": model.embedding_dim,
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
        "dropout": model.dropout,
    }


def checkpoint_payload(
    state_dict: Mapping[str, torch.Tensor], model: CharacterLSTM, training_mode: str
) -> dict[str, object]:
    """Return metadata plus weights, never any training records or samples."""
    return {
        "format_version": 1,
        "training_mode": training_mode,
        "model_config": model_config(model),
        "state_dict": dict(state_dict),
    }
