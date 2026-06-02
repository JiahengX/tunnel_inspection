"""Checkpoint helpers for SAM1 decoder fine-tuning."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def save_decoder_checkpoint(
    path: Path,
    mask_decoder: nn.Module,
    epoch: int,
    val_iou: float,
    prompt_type: str,
) -> None:
    """Save only the trainable mask decoder state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "val_iou": val_iou,
            "prompt_type": prompt_type,
            "mask_decoder": mask_decoder.state_dict(),
        },
        path,
    )


def load_decoder_checkpoint(path: Path, mask_decoder: nn.Module, device: str | torch.device) -> dict:
    """Load a fine-tuned mask decoder state into a SAM model."""
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("mask_decoder", checkpoint)
    mask_decoder.load_state_dict(state_dict)
    return checkpoint

