"""Learnable class embeddings for tunnel defect segmentation."""

from __future__ import annotations

import torch
from torch import nn


class DefectEmbeddings(nn.Module):
    """Generate learnable embeddings for crack, water stain, and spalling."""

    def __init__(self, num_classes: int = 3, embed_dim: int = 256) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(num_classes, embed_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        """Return class embeddings expanded to shape [B, num_classes, C]."""
        if device is None:
            device = self.embedding.weight.device

        # class_ids: [num_classes]
        class_ids = torch.arange(self.num_classes, device=device)
        # embeddings: [num_classes, C]
        embeddings = self.embedding(class_ids)
        # embeddings: [B, num_classes, C]
        return embeddings.unsqueeze(0).expand(batch_size, -1, -1)

