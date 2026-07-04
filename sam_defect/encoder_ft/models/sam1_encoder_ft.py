"""SAM1 wrapper for joint decoder-adapter and image-encoder fine-tuning."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from sam_defect.encoder_ft.modules.freezing import freeze_image_encoder_except_last_blocks
from sam_defect.fine_tuning.models.sam1_decoder_ft import import_sam_registry
from sam_defect.fine_tuning.modules.adapter_utils import adapter_parameters, attach_adapters


class Sam1EncoderFineTuner(nn.Module):
    """Train decoder adapters plus selected SAM1 image encoder layers."""

    def __init__(
        self,
        sam_checkpoint: Path,
        model_type: str = "vit_b",
        device: str | torch.device = "cuda",
        adapter_position: str = "mlp",
        adapter_bottleneck_dim: int = 64,
        train_last_n: int = 3,
        train_neck: bool = True,
    ) -> None:
        super().__init__()
        sam_model_registry = import_sam_registry()
        self.sam = sam_model_registry[model_type](checkpoint=str(sam_checkpoint))
        self.adapter_position = adapter_position
        self.adapter_bottleneck_dim = adapter_bottleneck_dim
        self.train_last_n = train_last_n
        self.train_neck = train_neck

        attach_adapters(
            self.sam.mask_decoder,
            adapter_position=adapter_position,
            bottleneck_dim=adapter_bottleneck_dim,
        )
        self.sam.to(device=device)
        self.freeze_for_encoder_ft()

    @property
    def device(self) -> torch.device:
        return self.sam.device

    @property
    def mask_decoder(self) -> nn.Module:
        return self.sam.mask_decoder

    def freeze_for_encoder_ft(self) -> None:
        """Freeze SAM except decoder adapters and selected image encoder layers."""
        for param in self.sam.parameters():
            param.requires_grad_(False)

        for param in adapter_parameters(self.sam.mask_decoder):
            param.requires_grad_(True)

        freeze_image_encoder_except_last_blocks(
            self.sam.image_encoder,
            train_last_n=self.train_last_n,
            train_neck=self.train_neck,
        )
        self.sam.prompt_encoder.eval()

    def parameter_summary(self) -> tuple[int, int, float]:
        total = sum(param.numel() for param in self.sam.parameters())
        trainable = sum(param.numel() for param in self.sam.parameters() if param.requires_grad)
        ratio = trainable / total if total else 0.0
        return total, trainable, ratio

    def forward_batch(
        self,
        batch: list[dict],
        prompt_type: str,
        multimask_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a batched decoder pass while allowing image encoder gradients."""
        images = [
            self.sam.preprocess(sample["image"].squeeze(0).to(self.device))
            for sample in batch
        ]
        input_images = torch.stack(images, dim=0)

        image_embeddings = self.sam.image_encoder(input_images)
        with torch.no_grad():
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
