"""SAM1 wrapper for mask decoder fine-tuning."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from sam_defect.decoder_ft.modules.adapter.adapter_utils import (
    attach_adapters,
    adapter_parameters,
    parse_adapter_layers,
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
        adapter_position: str = "mlp",
        adapter_bottleneck_dim: int = 64,
        adapter_layers: str | None = None,
        train_target: str = "adapter",
    ) -> None:
        super().__init__()
        sam_model_registry = import_sam_registry()
        self.sam = sam_model_registry[model_type](checkpoint=str(sam_checkpoint))
        self.adapter_position = adapter_position
        self.adapter_bottleneck_dim = adapter_bottleneck_dim
        self.adapter_layers = parse_adapter_layers(adapter_layers)
        self.train_target = train_target
        if train_target == "adapter":
            attach_adapters(
                self.sam.mask_decoder,
                adapter_position=adapter_position,
                bottleneck_dim=adapter_bottleneck_dim,
                layer_indices=self.adapter_layers,
            )
        elif train_target != "output_head":
            raise ValueError(f"Unsupported train_target: {train_target}")
        self.sam.to(device=device)
        self.freeze_for_fine_tuning()

    @property
    def device(self) -> torch.device:
        return self.sam.device

    @property
    def mask_decoder(self) -> nn.Module:
        return self.sam.mask_decoder

    def freeze_for_fine_tuning(self) -> None:
        """Freeze SAM weights and train only the selected fine-tuning target."""
        self.sam.image_encoder.eval()
        self.sam.prompt_encoder.eval()
        self.sam.mask_decoder.train()

        for param in self.sam.parameters():
            param.requires_grad_(False)

        for param in self.fine_tune_parameters():
            param.requires_grad_(True)

    def fine_tune_parameters(self) -> list[nn.Parameter]:
        """Return parameters selected for fine-tuning."""
        if self.train_target == "adapter":
            return adapter_parameters(self.sam.mask_decoder)
        decoder = self.sam.mask_decoder
        params: list[nn.Parameter] = []
        params.extend(decoder.output_upscaling.parameters())
        params.extend(decoder.output_hypernetworks_mlps.parameters())
        return params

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

    def forward_batch(
        self,
        batch: list[dict],
        prompt_type: str,
        multimask_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a true batched decoder pass for one prompt per image.

        This returns SAM low-resolution logits with shape [B, 1, 256, 256].
        Training uses these logits directly and resizes GT masks to match.
        """
        images = [
            self.sam.preprocess(sample["image"].squeeze(0).to(self.device))
            for sample in batch
        ]
        input_images = torch.stack(images, dim=0)

        with torch.no_grad():
            image_embeddings = self.sam.image_encoder(input_images)
            if prompt_type == "point":
                points = (
                    torch.cat([sample["point_coords"] for sample in batch], dim=0).to(self.device),
                    torch.cat([sample["point_labels"] for sample in batch], dim=0).to(self.device),
                )
                boxes = None
            else:
                points = None
                boxes = torch.cat([sample["box"] for sample in batch], dim=0).to(self.device)

            sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
                points=points,
                boxes=boxes,
                masks=None,
            )

        return self._batched_mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
        )

    def _batched_mask_decoder(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mask decoder path for batched one-prompt-per-image training."""
        decoder = self.sam.mask_decoder
        batch_size = sparse_prompt_embeddings.shape[0]
        output_tokens = torch.cat([decoder.iou_token.weight, decoder.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        src = image_embeddings + dense_prompt_embeddings
        pos_src = image_pe.expand(batch_size, -1, -1, -1)
        b, c, h, w = src.shape

        hs, src = decoder.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + decoder.num_mask_tokens), :]

        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = decoder.output_upscaling(src)
        hyper_in = torch.stack(
            [
                decoder.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
                for i in range(decoder.num_mask_tokens)
            ],
            dim=1,
        )
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)
        iou_pred = decoder.iou_prediction_head(iou_token_out)

        mask_slice = slice(1, None) if multimask_output else slice(0, 1)
        return masks[:, mask_slice, :, :], iou_pred[:, mask_slice]
