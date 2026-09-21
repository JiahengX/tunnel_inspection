"""Atrous Spatial Pyramid Pooling for the YOLO26 P5 feature map."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from ultralytics.nn.modules import Conv


class ASPP(nn.Module):
    """Fuse parallel 1x1 and dilated 3x3 convolution branches."""

    def __init__(self, c1: int, c2: int) -> None:
        super().__init__()
        if c2 % 4 != 0:
            raise ValueError(f"ASPP output channels must be divisible by four, got {c2}")

        branch_channels = c2 // 4
        self.branches = nn.ModuleList(
            (
                Conv(c1, branch_channels, k=1, s=1),
                Conv(c1, branch_channels, k=3, s=1, p=1, d=1),
                Conv(c1, branch_channels, k=3, s=1, p=3, d=3),
                Conv(c1, branch_channels, k=3, s=1, p=6, d=6),
            )
        )
        self.fusion = Conv(c2, c2, k=1, s=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1))
