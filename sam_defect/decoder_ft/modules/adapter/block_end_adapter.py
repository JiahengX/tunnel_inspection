"""Block-end adapters for SAM1 TwoWayTransformer blocks."""

from __future__ import annotations

from collections.abc import Iterable
from types import MethodType

from torch import Tensor, nn

from sam_defect.decoder_ft.modules.adapter.bottleneck_adapter import BottleneckAdapter


def _forward_with_block_end_adapter(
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
    queries = self.norm3(queries)

    q = queries + query_pe
    k = keys + key_pe
    attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
    keys = keys + attn_out
    keys = self.norm4(keys)
    keys = keys + self.block_end_adapter(keys)

    return queries, keys


def attach_block_end_adapters(
    mask_decoder: nn.Module,
    embed_dim: int = 256,
    bottleneck_dim: int = 64,
    layer_indices: Iterable[int] | None = None,
) -> None:
    """Attach bottleneck adapters after each TwoWayTransformer block."""
    layers = mask_decoder.transformer.layers
    selected = set(range(len(layers))) if layer_indices is None else set(layer_indices)
    invalid = selected.difference(range(len(layers)))
    if invalid:
        raise ValueError(f"Invalid adapter layer indices: {sorted(invalid)}")

    for index, layer in enumerate(layers):
        if index not in selected:
            continue
        if not hasattr(layer, "block_end_adapter"):
            layer.block_end_adapter = BottleneckAdapter(embed_dim, bottleneck_dim)
        layer.forward = MethodType(_forward_with_block_end_adapter, layer)
