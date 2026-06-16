"""Small runtime helpers for SAM decoder fine-tuning."""

from __future__ import annotations

import random
import warnings
from pathlib import Path

import numpy as np
import torch


def resolve_split_path(path: Path, split_name: str) -> Path:
    """Resolve either a split file or a split directory."""
    if path.is_file():
        return path
    if path.is_dir():
        return path / f"{split_name}.txt"
    txt_path = path.with_suffix(".txt")
    if txt_path.exists():
        return txt_path
    return path


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    """Use CPU when CUDA was requested but is unavailable."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA is unavailable; falling back to CPU.", stacklevel=2)
        return "cpu"
    return device

