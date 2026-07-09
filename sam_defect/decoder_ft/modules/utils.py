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


def resolve_device(device: str, gpu_id: int | None = None) -> str:
    """Resolve the runtime device and optionally bind the process to one GPU."""
    if gpu_id is not None and not device.startswith("cuda"):
        raise ValueError("--gpu_id can only be used with a CUDA device.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA is unavailable; falling back to CPU.", stacklevel=2)
        return "cpu"
    if gpu_id is not None:
        gpu_count = torch.cuda.device_count()
        if not 0 <= gpu_id < gpu_count:
            raise ValueError(
                f"Invalid --gpu_id {gpu_id}; available CUDA GPU IDs are 0 to {gpu_count - 1}."
            )
        torch.cuda.set_device(gpu_id)
        return f"cuda:{gpu_id}"
    return device
