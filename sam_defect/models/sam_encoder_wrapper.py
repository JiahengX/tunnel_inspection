"""Wrapper for SAM image encoder outputs used by SAM-Defect."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MockSamImageEncoder(nn.Module):
    """Lightweight CPU-friendly encoder that mimics SAM feature shape."""

    def __init__(self, embed_dim: int = 256, output_size: int = 64) -> None:
        super().__init__()
        self.output_size = output_size
        self.proj = nn.Sequential(
            nn.Conv2d(3, embed_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return mock image embedding with shape [B, C, 64, 64]."""
        # image: [B, 3, H, W]
        # pooled: [B, 3, 64, 64]
        pooled = F.adaptive_avg_pool2d(image, output_size=(self.output_size, self.output_size))
        # image_embedding: [B, C, 64, 64]
        return self.proj(pooled)


class SamEncoderWrapper(nn.Module):
    """Normalize SAM image encoder access behind a stable feature interface."""

    def __init__(
        self,
        image_encoder: nn.Module | None = None,
        embed_dim: int = 256,
        output_size: int = 64,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.image_encoder = image_encoder or MockSamImageEncoder(
            embed_dim=embed_dim,
            output_size=output_size,
        )
        if freeze_encoder:
            for param in self.image_encoder.parameters():
                param.requires_grad_(False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return image embedding with shape [B, C, H_feat, W_feat]."""
        # image: [B, 3, H, W]
        # image_embedding: [B, C, H_feat, W_feat]
        image_embedding = self.image_encoder(image)
        if image_embedding.ndim != 4:
            raise ValueError(
                "SAM image encoder must return a 4D tensor with shape [B, C, H, W]."
            )
        return image_embedding

