"""SAM-Defect Stage 1 MVP model."""

from __future__ import annotations

import torch
from torch import nn

from sam_defect.models.sam_encoder_wrapper import SamEncoderWrapper
from sam_defect.modules.attention.cross_attention import DefectCrossAttention
from sam_defect.modules.decoder.mask_heads import DefectMaskHead
from sam_defect.modules.embeddings.defect_embeddings import DefectEmbeddings
from sam_defect.modules.fusion.feature_fusion import FeatureFusion


class SamDefectModel(nn.Module):
    """Minimal task-aware defect segmentation model built around SAM features."""

    def __init__(
        self,
        num_classes: int = 3,
        embed_dim: int = 256,
        num_heads: int = 8,
        image_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.encoder = SamEncoderWrapper(image_encoder=image_encoder, embed_dim=embed_dim)
        self.defect_embeddings = DefectEmbeddings(num_classes=num_classes, embed_dim=embed_dim)
        self.cross_attention = DefectCrossAttention(embed_dim=embed_dim, num_heads=num_heads)
        self.feature_fusion = FeatureFusion(init_alpha=0.1)
        self.mask_head = DefectMaskHead(embed_dim=embed_dim, num_classes=num_classes)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return mask logits with shape [B, 3, H_feat, W_feat]."""
        # image: [B, 3, H, W]
        # image_feature: [B, C, H_feat, W_feat]
        image_feature = self.encoder(image)

        # defect_embeddings: [B, 3, C]
        defect_embeddings = self.defect_embeddings(
            batch_size=image_feature.shape[0],
            device=image_feature.device,
        )

        # task_feature: [B, C, H_feat, W_feat]
        task_feature = self.cross_attention(image_feature, defect_embeddings)
        # fused_feature: [B, C, H_feat, W_feat]
        fused_feature = self.feature_fusion(image_feature, task_feature)
        # mask_logits: [B, 3, H_feat, W_feat]
        return self.mask_head(fused_feature)

    def forward_with_features(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return intermediate tensors for Stage 1 shape verification."""
        # image: [B, 3, H, W]
        # image_feature: [B, C, H_feat, W_feat]
        image_feature = self.encoder(image)
        # defect_embeddings: [B, 3, C]
        defect_embeddings = self.defect_embeddings(image_feature.shape[0], image_feature.device)
        # task_feature: [B, C, H_feat, W_feat]
        task_feature = self.cross_attention(image_feature, defect_embeddings)
        # fused_feature: [B, C, H_feat, W_feat]
        fused_feature = self.feature_fusion(image_feature, task_feature)
        # mask_logits: [B, 3, H_feat, W_feat]
        mask_logits = self.mask_head(fused_feature)

        return {
            "image_feature": image_feature,
            "defect_embeddings": defect_embeddings,
            "task_feature": task_feature,
            "fused_feature": fused_feature,
            "mask_logits": mask_logits,
        }
