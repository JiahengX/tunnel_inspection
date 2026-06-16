"""SAM1 wrapper for mask decoder fine-tuning."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from sam_defect.fine_tuning.modules.bottleneck_adapter import (
    adapter_parameters,
    attach_bottleneck_adapters,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def import_sam_registry():
    """Import SAM registry without modifying sam1_origin source code."""
    try:
        from segment_anything import sam_model_registry

        return sam_model_registry
    except ImportError:
        local_sam_repo = PROJECT_ROOT / "sam1_origin"
        if local_sam_repo.exists():
            sys.path.insert(0, str(local_sam_repo))
        from segment_anything import sam_model_registry

        return sam_model_registry


class Sam1DecoderFineTuner(nn.Module):
    """Train only bottleneck adapters inserted into SAM1 mask decoder."""

    def __init__(
        self,
        sam_checkpoint: Path,
        model_type: str = "vit_b",
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        sam_model_registry = import_sam_registry()
        self.sam = sam_model_registry[model_type](checkpoint=str(sam_checkpoint))
        attach_bottleneck_adapters(self.sam.mask_decoder)
        self.sam.to(device=device)
        self.freeze_for_adapter_training()

    @property
    def device(self) -> torch.device:
        return self.sam.device

    @property
    def mask_decoder(self) -> nn.Module:
        return self.sam.mask_decoder

    def freeze_for_adapter_training(self) -> None:
        """Freeze all SAM weights and train only bottleneck adapter parameters."""
        self.sam.image_encoder.eval()
        self.sam.prompt_encoder.eval()
        self.sam.mask_decoder.train()

        for param in self.sam.parameters():
            param.requires_grad_(False)
        for param in adapter_parameters(self.sam.mask_decoder):
            param.requires_grad_(True)

    def parameter_summary(self) -> tuple[int, int, float]:
        """Return total params, trainable params, and trainable ratio."""
        total = sum(param.numel() for param in self.sam.parameters())
        trainable = sum(param.numel() for param in self.sam.parameters() if param.requires_grad)
        ratio = trainable / total if total else 0.0
        return total, trainable, ratio

    def forward_single(
        self,
        transformed_image: torch.Tensor,
        original_size: tuple[int, int],
        point_coords: torch.Tensor | None = None,
        point_labels: torch.Tensor | None = None,
        box: torch.Tensor | None = None,
        multimask_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one promptable segmentation pass.

        Args:
            transformed_image: Tensor with shape [1, 3, H_in, W_in], resized by SAM transform.
            original_size: Original image size as (H, W).
            point_coords: Optional point tensor with shape [1, N, 2] in transformed coordinates.
            point_labels: Optional label tensor with shape [1, N].
            box: Optional box tensor with shape [1, 4] in transformed coordinates.
        """
        input_size = tuple(transformed_image.shape[-2:])
        image = transformed_image.to(self.device)

        with torch.no_grad():
            image_embeddings = self.sam.image_encoder(self.sam.preprocess(image))
            points = (
                point_coords.to(self.device),
                point_labels.to(self.device),
            ) if point_coords is not None else None
            sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
                points=points,
                boxes=box.to(self.device) if box is not None else None,
                masks=None,
            )

        low_res_logits, iou_predictions = self.sam.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
        )
        mask_logits = self.sam.postprocess_masks(low_res_logits, input_size, original_size)
        return mask_logits, iou_predictions
