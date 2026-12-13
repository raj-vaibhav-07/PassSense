"""Private-file loaders. They intentionally never log password values."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .vocab import MAX_PASSWORD_LENGTH, MIN_PASSWORD_LENGTH, Vocabulary


def read_approved_lines(path: Path, vocab: Vocabulary, limit: int | None = None) -> list[str]:
    """Read approved rows; invalid values are silently skipped to avoid data disclosure."""
    values: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for raw in source:
            value = raw.rstrip("\r\n")
            if MIN_PASSWORD_LENGTH <= len(value) <= MAX_PASSWORD_LENGTH and vocab.is_allowed(value):
                values.append(value)
                if limit is not None and len(values) >= limit:
                    break
    return values


class PasswordDataset(Dataset[torch.Tensor]):
    def __init__(self, values: Iterable[str], vocab: Vocabulary) -> None:
        self._encoded = [torch.tensor(vocab.encode(value), dtype=torch.long) for value in values]

    def __len__(self) -> int:
        return len(self._encoded)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self._encoded[index]


def collate_sequences(batch: list[torch.Tensor], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return shifted input/target tensors, padded only at sequence ends."""
    if not batch:
        raise ValueError("Cannot collate an empty password batch")
    inputs = [sample[:-1] for sample in batch]
    targets = [sample[1:] for sample in batch]
    return (
        pad_sequence(inputs, batch_first=True, padding_value=pad_id),
        pad_sequence(targets, batch_first=True, padding_value=pad_id),
    )
