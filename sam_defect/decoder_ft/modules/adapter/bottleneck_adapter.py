"""Bottleneck adapters for SAM1 TwoWayTransformer blocks."""

from __future__ import annotations

from collections.abc import Iterable
from types import MethodType

import torch
from torch import Tensor, nn


class BottleneckAdapter(nn.Module):
    """Residual bottleneck adapter: Linear(256->64), GELU, Linear(64->256)."""

    def __init__(self, embed_dim: int = 256, bottleneck_dim: int = 64) -> None:
        super().__init__()
        self.down = nn.Linear(embed_dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.up(self.activation(self.down(x)))


def _forward_with_bottleneck_adapter(
    self,
    queries: Tensor,
    keys: Tensor,
    query_pe: Tensor,
    key_pe: Tensor,
) -> tuple[Tensor, Tensor]:
    if self.skip_first_layer_pe:
        queries = self.self_attn(q=queries, k=queries, v=queries)
    else:
        q = queries + query_pe
        attn_out = self.self_attn(q=q, k=q, v=queries)
        queries = queries + attn_out
    queries = self.norm1(queries)

    q = queries + query_pe
    k = keys + key_pe
    attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
    queries = queries + attn_out
    queries = self.norm2(queries)

    mlp_out = self.mlp(queries)
    queries = queries + mlp_out
    queries = queries + self.adapter(queries)
    queries = self.norm3(queries)

    q = queries + query_pe
    k = keys + key_pe
    attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
    keys = keys + attn_out
    keys = self.norm4(keys)

    return queries, keys


def attach_bottleneck_adapters(
    mask_decoder: nn.Module,
    embed_dim: int = 256,
    bottleneck_dim: int = 64,
    layer_indices: Iterable[int] | None = None,
) -> None:
    """Attach bottleneck adapters after each TwoWayTransformer block MLP."""
    layers = mask_decoder.transformer.layers
    selected = set(range(len(layers))) if layer_indices is None else set(layer_indices)
    invalid = selected.difference(range(len(layers)))
    if invalid:
        raise ValueError(f"Invalid adapter layer indices: {sorted(invalid)}")

    for index, layer in enumerate(layers):
        if index not in selected:
            continue
        if not hasattr(layer, "adapter"):
            layer.adapter = BottleneckAdapter(embed_dim, bottleneck_dim)
        layer.forward = MethodType(_forward_with_bottleneck_adapter, layer)


def adapter_parameters(mask_decoder: nn.Module) -> list[nn.Parameter]:
    """Return trainable bottleneck adapter parameters only."""
    params: list[nn.Parameter] = []
    for layer in mask_decoder.transformer.layers:
        if hasattr(layer, "adapter"):
            params.extend(layer.adapter.parameters())
    return params


def adapter_state_dict(mask_decoder: nn.Module) -> dict[str, Tensor]:
    """Return only bottleneck adapter weights from a mask decoder."""
    return {
        name: value
        for name, value in mask_decoder.state_dict().items()
        if ".adapter." in name
    }


def load_adapter_state_dict(mask_decoder: nn.Module, state_dict: dict[str, Tensor]) -> None:
    """Load bottleneck adapter weights into an already-adapted mask decoder."""
    current_state = mask_decoder.state_dict()
    current_state.update(state_dict)
    mask_decoder.load_state_dict(current_state)
