"""Feature fusion module for image and task-aware features."""

from __future__ import annotations

import torch
from torch import nn


class FeatureFusion(nn.Module):
    """Fuse image features with task-aware features using a learnable scale."""

    def __init__(self, init_alpha: float = 0.1) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward(self, image_feature: torch.Tensor, task_feature: torch.Tensor) -> torch.Tensor:
        """Return fused feature with shape [B, C, H, W]."""
        # image_feature: [B, C, H, W]
        # task_feature: [B, C, H, W]
        # fused_feature: [B, C, H, W]
        return image_feature + self.alpha * task_feature

