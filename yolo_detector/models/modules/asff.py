"""Adaptive Spatial Feature Fusion for three detection scales."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from ultralytics.nn.modules import Detect


class ConvBNAct(nn.Sequential):
    """A minimal 1x1 channel projection used inside ASFF."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class ASFF(nn.Module):
    """Align three feature maps and fuse them with per-pixel softmax weights."""

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int,
        target_index: int,
        compression_channels: int = 8,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError(f"ASFF expects exactly three input scales, got {len(in_channels)}")
        if target_index not in range(3):
            raise ValueError(f"target_index must be 0, 1, or 2, got {target_index}")

        self.in_channels = tuple(int(channels) for channels in in_channels)
        self.out_channels = int(out_channels)
        self.target_index = target_index
        self.projections = nn.ModuleList(
            ConvBNAct(channels, self.out_channels) for channels in self.in_channels
        )
        self.weight_features = nn.ModuleList(
            ConvBNAct(self.out_channels, compression_channels) for _ in self.in_channels
        )
        self.weight_logits = nn.Conv2d(
            compression_channels * len(self.in_channels),
            len(self.in_channels),
            kernel_size=1,
        )

    def forward(self, inputs: list[Tensor]) -> Tensor:
        if len(inputs) != len(self.in_channels):
            raise ValueError(f"ASFF expects three tensors, got {len(inputs)}")

        target_size = inputs[self.target_index].shape[-2:]
        aligned: list[Tensor] = []
        for feature, projection in zip(inputs, self.projections):
            projected = projection(feature)
            if projected.shape[-2:] != target_size:
                projected = F.interpolate(
                    projected,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            aligned.append(projected)

        weight_features = torch.cat(
            [weight_feature(feature) for weight_feature, feature in zip(self.weight_features, aligned)],
            dim=1,
        )
        weights = self.weight_logits(weight_features).softmax(dim=1)
        return sum(feature * weights[:, index : index + 1] for index, feature in enumerate(aligned))


class ASFFDetect(Detect):
    """Preserve the standard Detect head while fusing its P3/P4/P5 inputs with ASFF."""

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 1,
        end2end: bool = True,
        ch: tuple[int, ...] = (),
    ) -> None:
        if len(ch) != 3:
            raise ValueError(f"ASFFDetect expects P3/P4/P5 channels, got {len(ch)} scales")
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        self.asff = nn.ModuleList(
            ASFF(ch, out_channels=channels, target_index=index)
            for index, channels in enumerate(ch)
        )

    def forward(self, inputs: list[Tensor]):
        fused = [fusion(inputs) for fusion in self.asff]
        return super().forward(fused)
