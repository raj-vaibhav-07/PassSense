"""Command-line centralized LSTM baseline."""

from __future__ import annotations

import argparse
import json
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoints import checkpoint_payload
from .data import PasswordDataset, collate_sequences, read_approved_lines
from .model import CharacterLSTM
from .training import evaluate, train_epoch
from .vocab import Vocabulary


def make_loader(values: list[str], vocab: Vocabulary, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = PasswordDataset(values, vocab)
    if not dataset:
        raise ValueError("The approved input produced zero valid records")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=partial(collate_sequences, pad_id=vocab.pad_id),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the centralized PassSense LSTM baseline")
    parser.add_argument("--data-root", type=Path, default=Path("private_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/central"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    vocab = Vocabulary()
    train_values = read_approved_lines(args.data_root / "train.txt", vocab)
    val_values = read_approved_lines(args.data_root / "val.txt", vocab)
    train_loader = make_loader(train_values, vocab, args.batch_size, shuffle=True)
    val_loader = make_loader(val_values, vocab, args.batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharacterLSTM(vocab.size, vocab.pad_id).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, device, vocab.pad_id)
        val_metrics = evaluate(model, val_loader, device, vocab.pad_id)
        record = {"epoch": epoch, "train_loss": train_metrics.loss, "val_loss": val_metrics.loss}
        history.append(record)
        print(json.dumps(record))
        if val_metrics.loss < best_loss:
            best_loss = val_metrics.loss
            torch.save(
                checkpoint_payload(model.state_dict(), model, training_mode="centralized"),
                args.output_dir / "best.pt",
            )
    (args.output_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
