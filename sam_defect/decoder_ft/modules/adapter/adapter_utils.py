"""Utilities for selecting and managing SAM1 decoder adapters."""

from __future__ import annotations

from collections.abc import Iterable

from torch import Tensor, nn

from sam_defect.decoder_ft.modules.adapter.block_end_adapter import attach_block_end_adapters
from sam_defect.decoder_ft.modules.adapter.bottleneck_adapter import attach_bottleneck_adapters


ADAPTER_PARAM_MARKERS = (".adapter.", ".block_end_adapter.")


def attach_adapters(
    mask_decoder: nn.Module,
    adapter_position: str = "mlp",
    embed_dim: int = 256,
    bottleneck_dim: int = 64,
    layer_indices: Iterable[int] | None = None,
) -> None:
    if adapter_position == "mlp":
        attach_bottleneck_adapters(mask_decoder, embed_dim, bottleneck_dim, layer_indices)
        return
    if adapter_position == "block_end":
        attach_block_end_adapters(mask_decoder, embed_dim, bottleneck_dim, layer_indices)
        return
    raise ValueError(f"Unsupported adapter position: {adapter_position}")


def parse_adapter_layers(value: str | None) -> tuple[int, ...] | None:
    """Parse comma-separated adapter layer indices; None means all layers."""
    if value is None or value.strip() == "":
        return None
    try:
        return tuple(int(item.strip()) for item in value.split(",") if item.strip() != "")
    except ValueError as exc:
        raise ValueError(f"Invalid adapter layer list: {value}") from exc


def adapter_parameters(mask_decoder: nn.Module) -> list[nn.Parameter]:
    """Return trainable adapter parameters only."""
    return [
        param
        for name, param in mask_decoder.named_parameters()
        if any(marker in name for marker in ADAPTER_PARAM_MARKERS)
    ]


def adapter_state_dict(mask_decoder: nn.Module) -> dict[str, Tensor]:
    """Return only adapter weights from a mask decoder."""
    return {
        name: value
        for name, value in mask_decoder.state_dict().items()
        if any(marker in name for marker in ADAPTER_PARAM_MARKERS)
    }


def load_adapter_state_dict(mask_decoder: nn.Module, state_dict: dict[str, Tensor]) -> None:
    """Load adapter weights into an already-adapted mask decoder."""
    current_state = mask_decoder.state_dict()
    current_state.update(state_dict)
    mask_decoder.load_state_dict(current_state)
