"""Shared non-private train/evaluate functions for centralized and FedAvg baselines."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    token_count: int


def _loss_sum(logits: torch.Tensor, targets: torch.Tensor, pad_id: int) -> tuple[torch.Tensor, int]:
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="sum")
    loss = criterion(logits.transpose(1, 2), targets)
    tokens = int((targets != pad_id).sum().item())
    return loss, tokens


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pad_id: int,
) -> EpochMetrics:
    model.train()
    total_loss, total_tokens = 0.0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, tokens = _loss_sum(model(inputs), targets, pad_id)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().item())
        total_tokens += tokens
    if total_tokens == 0:
        raise ValueError("No non-padding training tokens were observed")
    return EpochMetrics(loss=total_loss / total_tokens, token_count=total_tokens)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, pad_id: int
) -> EpochMetrics:
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        loss, tokens = _loss_sum(model(inputs), targets, pad_id)
        total_loss += float(loss.item())
        total_tokens += tokens
    if total_tokens == 0:
        raise ValueError("No non-padding evaluation tokens were observed")
    return EpochMetrics(loss=total_loss / total_tokens, token_count=total_tokens)
