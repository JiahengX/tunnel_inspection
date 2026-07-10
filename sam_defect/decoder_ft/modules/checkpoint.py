"""Checkpoint helpers for SAM1 decoder fine-tuning."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from sam_defect.decoder_ft.modules.adapter.adapter_utils import (
    adapter_state_dict,
    load_adapter_state_dict,
)


def fine_tuned_state_dict(mask_decoder: nn.Module, train_target: str = "adapter") -> dict[str, torch.Tensor]:
    """Return the fine-tuned subset of mask decoder weights."""
    if train_target == "adapter":
        return adapter_state_dict(mask_decoder)
    if train_target == "output_head":
        return {
            name: value
            for name, value in mask_decoder.state_dict().items()
            if name.startswith("output_upscaling.") or name.startswith("output_hypernetworks_mlps.")
        }
    raise ValueError(f"Unsupported train_target: {train_target}")


def save_adapter_checkpoint(
    path: Path,
    mask_decoder: nn.Module,
    epoch: int,
    val_iou: float,
    prompt_type: str,
    adapter_position: str = "mlp",
    adapter_bottleneck_dim: int | None = None,
    adapter_layers: str | None = None,
    train_target: str = "adapter",
) -> None:
    """Save only fine-tuned mask decoder parameters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "val_iou": val_iou,
            "prompt_type": prompt_type,
            "adapter_type": "bottleneck",
            "adapter_position": adapter_position,
            "adapter_bottleneck_dim": adapter_bottleneck_dim,
            "adapter_layers": adapter_layers,
            "train_target": train_target,
            "adapter": fine_tuned_state_dict(mask_decoder, train_target),
        },
        path,
    )


def load_adapter_checkpoint(path: Path, mask_decoder: nn.Module, device: str | torch.device) -> dict:
    """Load bottleneck adapter parameters into an adapted SAM mask decoder."""
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("adapter", checkpoint)
    load_adapter_state_dict(mask_decoder, state_dict)
    return checkpoint


def save_training_checkpoint(
    path: Path,
    mask_decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    best_iou: float,
    prompt_type: str,
    adapter_position: str = "mlp",
    adapter_bottleneck_dim: int | None = None,
    adapter_layers: str | None = None,
    train_target: str = "adapter",
) -> None:
    """Save fine-tuned weights and optimizer state for interruption-safe training."""
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "best_iou": best_iou,
        "prompt_type": prompt_type,
        "adapter_type": "bottleneck",
        "adapter_position": adapter_position,
        "adapter_bottleneck_dim": adapter_bottleneck_dim,
        "adapter_layers": adapter_layers,
        "train_target": train_target,
        "adapter": fine_tuned_state_dict(mask_decoder, train_target),
        "optimizer": optimizer.state_dict(),
    }
    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()
    torch.save(checkpoint, path)


def load_training_checkpoint(
    path: Path,
    mask_decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: str | torch.device,
) -> tuple[int, float]:
    """Restore adapter, optimizer, and scaler state; return next epoch and best IoU."""
    checkpoint = load_adapter_checkpoint(path, mask_decoder, device)
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    last_epoch = int(checkpoint.get("epoch", 0))
    best_iou = float(checkpoint.get("best_iou", checkpoint.get("val_iou", -1.0)))
    return last_epoch + 1, best_iou
