"""TensorBoard logging helpers for decoder fine-tuning."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter


def create_tensorboard_writer(output_dir: Path, log_dir: Path | None) -> SummaryWriter:
    """Create a TensorBoard writer with one run directory per experiment."""
    if log_dir is None:
        resolved_log_dir = output_dir / "tensorboard"
    else:
        resolved_log_dir = log_dir / output_dir.name
    writer = SummaryWriter(log_dir=str(resolved_log_dir))
    print(f"TensorBoard log dir: {resolved_log_dir}")
    return writer


def log_epoch_metrics(
    writer: SummaryWriter,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    optimizer: torch.optim.Optimizer,
    best_iou: float,
    epoch: int,
) -> None:
    """Write train/val scalar metrics for one epoch."""
    for key, value in train_metrics.items():
        writer.add_scalar(f"{key}/train", value, epoch)
    for key, value in val_metrics.items():
        writer.add_scalar(f"{key}/val", value, epoch)
    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
    writer.add_scalar("best_iou", best_iou, epoch)
