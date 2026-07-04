"""Checkpoint helpers for image encoder fine-tuning."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def trainable_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return state dict entries for current trainable parameters only."""
    state = module.state_dict()
    trainable_names = {name for name, param in module.named_parameters() if param.requires_grad}
    return {name: state[name] for name in trainable_names if name in state}


def load_named_state_dict(module: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load a partial named state dict into a module."""
    current_state = module.state_dict()
    normalized_state: dict[str, torch.Tensor] = {}
    for name, value in state_dict.items():
        if name in current_state:
            normalized_state[name] = value
        elif name.startswith("sam.") and name[4:] in current_state:
            normalized_state[name[4:]] = value
        elif f"sam.{name}" in current_state:
            normalized_state[f"sam.{name}"] = value

    current_state.update(normalized_state)
    module.load_state_dict(current_state)


def save_encoder_ft_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    val_iou: float,
    prompt_type: str,
    adapter_position: str,
    adapter_bottleneck_dim: int,
    train_last_n: int,
    train_neck: bool,
) -> None:
    """Save fine-tuned trainable parameters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "val_iou": val_iou,
            "prompt_type": prompt_type,
            "adapter_type": "bottleneck",
            "adapter_position": adapter_position,
            "adapter_bottleneck_dim": adapter_bottleneck_dim,
            "train_last_n": train_last_n,
            "train_neck": train_neck,
            "model": trainable_state_dict(model),
        },
        path,
    )


def load_encoder_ft_checkpoint(path: Path, module: nn.Module, device: str | torch.device) -> dict:
    """Load fine-tuned trainable parameters into an already prepared module."""
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    load_named_state_dict(module, state_dict)
    return checkpoint


def save_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    best_iou: float,
    prompt_type: str,
    adapter_position: str,
    adapter_bottleneck_dim: int,
    train_last_n: int,
    train_neck: bool,
) -> None:
    """Save trainable parameters and optimizer state for interruption-safe training."""
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "best_iou": best_iou,
        "prompt_type": prompt_type,
        "adapter_type": "bottleneck",
        "adapter_position": adapter_position,
        "adapter_bottleneck_dim": adapter_bottleneck_dim,
        "train_last_n": train_last_n,
        "train_neck": train_neck,
        "model": trainable_state_dict(model),
        "optimizer": optimizer.state_dict(),
    }
    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()
    torch.save(checkpoint, path)


def load_training_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: str | torch.device,
) -> tuple[int, float]:
    """Restore trainable parameters, optimizer, and scaler; return next epoch and best IoU."""
    checkpoint = load_encoder_ft_checkpoint(path, model, device)
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    last_epoch = int(checkpoint.get("epoch", 0))
    best_iou = float(checkpoint.get("best_iou", checkpoint.get("val_iou", -1.0)))
    return last_epoch + 1, best_iou
