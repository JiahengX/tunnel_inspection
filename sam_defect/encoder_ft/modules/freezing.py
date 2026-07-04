"""Freezing and optimizer helpers for SAM image encoder fine-tuning."""

from __future__ import annotations

from torch import nn

from sam_defect.fine_tuning.modules.adapter_utils import adapter_parameters


def freeze_image_encoder_except_last_blocks(
    image_encoder: nn.Module,
    train_last_n: int = 3,
    train_neck: bool = True,
) -> None:
    """Freeze image encoder except the last N Transformer blocks and optional neck."""
    for param in image_encoder.parameters():
        param.requires_grad_(False)

    blocks = getattr(image_encoder, "blocks", None)
    if blocks is None:
        raise AttributeError("image_encoder does not have a 'blocks' attribute.")
    if train_last_n < 0:
        raise ValueError("train_last_n must be non-negative.")
    if train_last_n > len(blocks):
        raise ValueError(f"train_last_n={train_last_n} exceeds encoder block count {len(blocks)}.")

    if train_last_n > 0:
        for block in blocks[-train_last_n:]:
            for param in block.parameters():
                param.requires_grad_(True)

    if train_neck:
        neck = getattr(image_encoder, "neck", None)
        if neck is None:
            raise AttributeError("image_encoder does not have a 'neck' attribute.")
        for param in neck.parameters():
            param.requires_grad_(True)


def trainable_parameter_names(module: nn.Module) -> list[str]:
    """Return all trainable parameter names."""
    return [name for name, param in module.named_parameters() if param.requires_grad]


def print_trainable_parameter_names(module: nn.Module) -> None:
    """Print all trainable parameter names before training starts."""
    print("Trainable parameters:")
    for name in trainable_parameter_names(module):
        print(name)


def image_encoder_last_block_parameters(image_encoder: nn.Module, train_last_n: int = 3) -> list[nn.Parameter]:
    blocks = getattr(image_encoder, "blocks")
    params: list[nn.Parameter] = []
    if train_last_n <= 0:
        return params
    for block in blocks[-train_last_n:]:
        params.extend(param for param in block.parameters() if param.requires_grad)
    return params


def image_encoder_neck_parameters(image_encoder: nn.Module) -> list[nn.Parameter]:
    neck = getattr(image_encoder, "neck")
    return [param for param in neck.parameters() if param.requires_grad]


def build_encoder_ft_param_groups(
    sam: nn.Module,
    adapter_lr: float,
    image_encoder_lr: float,
    train_last_n: int = 3,
) -> list[dict]:
    """Build optimizer parameter groups for decoder adapters and image encoder parts."""
    groups: list[dict] = [
        {
            "name": "decoder_adapter",
            "params": adapter_parameters(sam.mask_decoder),
            "lr": adapter_lr,
        },
        {
            "name": "image_encoder_last_blocks",
            "params": image_encoder_last_block_parameters(sam.image_encoder, train_last_n),
            "lr": image_encoder_lr,
        },
        {
            "name": "image_encoder_neck",
            "params": image_encoder_neck_parameters(sam.image_encoder),
            "lr": image_encoder_lr,
        },
    ]
    return [group for group in groups if group["params"]]
