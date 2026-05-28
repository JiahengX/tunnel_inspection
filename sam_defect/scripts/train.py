#!/usr/bin/env python3
"""Stage 1 mock forward entrypoint for SAM-Defect MVP."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sam_defect.models.sam_defect_model import SamDefectModel


def main() -> None:
    device = torch.device("cpu")
    model = SamDefectModel(num_classes=3, embed_dim=256).to(device)
    model.eval()

    image = torch.randn(2, 3, 1024, 1024, device=device)
    with torch.no_grad():
        outputs = model.forward_with_features(image)

    print(f"Input image shape: {image.shape}")
    print(f"Image feature shape: {outputs['image_feature'].shape}")
    print(f"Defect embeddings shape: {outputs['defect_embeddings'].shape}")
    print(f"Task feature shape: {outputs['task_feature'].shape}")
    print(f"Fused feature shape: {outputs['fused_feature'].shape}")
    print(f"Mask logits shape: {outputs['mask_logits'].shape}")


if __name__ == "__main__":
    main()
