"""Cross attention between image features and defect embeddings."""

from __future__ import annotations

import torch
from torch import nn


class DefectCrossAttention(nn.Module):
    """Inject defect semantics into each spatial image token."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, image_feature: torch.Tensor, defect_embeddings: torch.Tensor) -> torch.Tensor:
        """Return task-aware feature with the same shape as image_feature.

        Args:
            image_feature: Tensor with shape [B, C, H, W].
            defect_embeddings: Tensor with shape [B, 3, C].
        """
        batch_size, channels, height, width = image_feature.shape

        # image_tokens: [B, H*W, C]
        image_tokens = image_feature.flatten(2).transpose(1, 2)
        # defect_embeddings: [B, 3, C]
        defect_tokens = defect_embeddings

        # attended_tokens: [B, H*W, C]
        attended_tokens, _ = self.attn(
            query=image_tokens,
            key=defect_tokens,
            value=defect_tokens,
            need_weights=False,
        )
        # task_tokens: [B, H*W, C]
        task_tokens = self.norm(image_tokens + attended_tokens)
        # task_feature: [B, C, H, W]
        return task_tokens.transpose(1, 2).reshape(batch_size, channels, height, width)

