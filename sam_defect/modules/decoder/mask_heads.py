"""Simple segmentation heads for SAM-Defect MVP."""

from __future__ import annotations

import torch
from torch import nn


class DefectMaskHead(nn.Module):
    """Project fused image features into multi-class defect mask logits."""

    def __init__(self, embed_dim: int = 256, num_classes: int = 3) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, num_classes, kernel_size=1),
        )

    def forward(self, fused_feature: torch.Tensor) -> torch.Tensor:
        """Return mask logits with shape [B, num_classes, H, W]."""
        # fused_feature: [B, C, H, W]
        # mask_logits: [B, num_classes, H, W]
        return self.head(fused_feature)
