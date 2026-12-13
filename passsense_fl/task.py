"""Shared Flower task functions; all metrics are aggregate only."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import PasswordDataset, collate_sequences, read_approved_lines
from .model import CharacterLSTM
from .training import evaluate, train_epoch
from .vocab import Vocabulary


def make_model(run_config: dict) -> CharacterLSTM:
    vocab = Vocabulary()
    return CharacterLSTM(
        vocab_size=vocab.size,
        pad_id=vocab.pad_id,
        embedding_dim=int(run_config["embedding-dim"]),
        hidden_dim=int(run_config["hidden-dim"]),
        num_layers=int(run_config["num-layers"]),
        dropout=float(run_config["dropout"]),
    )


def load_client_loader(data_root: str, partition_id: int, batch_size: int, shuffle: bool) -> DataLoader:
    vocab = Vocabulary()
    path = Path(data_root) / f"client_{partition_id + 1:02d}.txt"
    dataset = PasswordDataset(read_approved_lines(path, vocab), vocab)
    if not dataset:
        raise ValueError(f"Client partition {partition_id + 1} contains no approved records")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=partial(collate_sequences, pad_id=vocab.pad_id))


def load_global_validation_loader(data_root: str, batch_size: int) -> DataLoader:
    vocab = Vocabulary()
    dataset = PasswordDataset(read_approved_lines(Path(data_root) / "val.txt", vocab), vocab)
    if not dataset:
        raise ValueError("Global validation set contains no approved records")
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=partial(collate_sequences, pad_id=vocab.pad_id))


def local_train(model: CharacterLSTM, loader: DataLoader, epochs: int, learning_rate: float, device: torch.device):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    metrics = None
    for _ in range(epochs):
        metrics = train_epoch(model, loader, optimizer, device, Vocabulary().pad_id)
    assert metrics is not None
    return metrics


def global_evaluate(model: CharacterLSTM, loader: DataLoader, device: torch.device):
    return evaluate(model, loader, device, Vocabulary().pad_id)
