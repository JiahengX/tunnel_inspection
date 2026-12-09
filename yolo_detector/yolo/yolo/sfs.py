"""Single-level spiral and dynamic snake sampling for the YOLO FPN.

Implements NS-FPN §3.2 and the released `diff_cross_attns.py` fusion:
https://github.com/mengduann/NS-FPN/blob/main/model/diff_cross_attns.py

The sampling reference is Deformable DETR, Copyright (c) 2020 SenseTime,
licensed under Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0),
as cited by the NS-FPN `SFS_MSDeformAttn` reference files. This implementation
uses a single level and chunked native PyTorch sampling.

Snake-SFS uses the center-outward continuity rule of Qi et al., ICCV 2023:
https://openaccess.thecvf.com/content/ICCV2023/html/Qi_Dynamic_Snake_Convolution_Based_on_Topological_Geometric_Constraints_for_Tubular_ICCV_2023_paper.html
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def generate_structured_grid(
    n_heads: int, n_points: int, n_levels: int = 1,
    base_radius: float = 1.0, radius_step: float = 1.0,
) -> Tensor:
    """Return Cartesian (x, y) offsets in Key pixels, indexed by head, level and point."""
    heads = torch.arange(n_heads, dtype=torch.float64)[:, None]
    points = torch.arange(n_points, dtype=torch.float64)[None, :]
    angle = math.tau * (heads / n_heads + points / n_points)
    radius = base_radius + points * radius_step
    offsets = torch.stack((radius * angle.cos(), radius * angle.sin()), dim=-1).float()
    return offsets[:, None].repeat(1, n_levels, 1, 1)


def query_centers(height: int, width: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    rows = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    cols = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    y, x = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2)


def sample_points(values: Tensor, centers: Tensor, offsets: Tensor, weights: Tensor) -> Tensor:
    """Sample normalized (x, y) offsets shared by all Queries or specified per Query."""
    batch, heads, channels, height, width = values.shape
    queries, points = centers.shape[0], offsets.shape[-2]
    if offsets.ndim == 3:
        offsets = offsets[None, None]
    locations = centers[None, :, None, None, :] + offsets
    grid = (2 * locations - 1).transpose(1, 2).expand(batch, -1, -1, -1, -1)
    grid = grid.reshape(batch * heads, queries, points, 2)
    sampled = F.grid_sample(
        values.reshape(batch * heads, channels, height, width), grid,
        mode="bilinear", padding_mode="zeros", align_corners=False,
    )
    weights = weights.transpose(1, 2).reshape(batch * heads, 1, queries, points)
    pooled = (sampled * weights).sum(dim=-1)
    return pooled.reshape(batch, heads * channels, queries).transpose(1, 2)


class _CrossScaleSampling(nn.Module):
    """Shared embeddings, attention and fusion for a two-input FPN lateral."""

    coordinate_buffers = ("offset_base",)

    def __init__(
        self, query_channels: int, key_channels: int, n_heads: int = 8, n_points: int = 4,
        n_levels: int = 1, chunk_size: int = 1024,
    ) -> None:
        super().__init__()
        if n_heads <= 0 or n_points <= 0 or n_levels != 1 or query_channels % n_heads or chunk_size <= 0:
            raise ValueError("SFS requires one level, positive heads/points/chunk size, and channels divisible by heads")
        self.n_heads = n_heads
        self.n_points = n_points
        self.n_levels = n_levels
        self.chunk_size = chunk_size
        self.query_conv = self._embedding(query_channels)
        self.key_projection = (
            nn.Conv2d(key_channels, query_channels, kernel_size=1, bias=False)
            if key_channels != query_channels else nn.Identity()
        )
        self.key_conv = self._embedding(query_channels)
        self.query_norm = nn.LayerNorm(query_channels)
        self.key_norm = nn.LayerNorm(query_channels)
        self.out_norm = nn.LayerNorm(query_channels)
        self.attention_weights = nn.Linear(query_channels, n_heads * n_points)
        self.value_proj = nn.Linear(query_channels, query_channels)
        self.output_proj = nn.Linear(query_channels, query_channels)
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        for projection in (self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)

    @staticmethod
    def _embedding(channels: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU())

    def _apply(self, fn, recurse=True):
        # Ultralytics saves half-precision model copies. Preserve the reference
        # FP32 coordinate buffers through save/load and dtype conversions.
        buffers = {name: self._buffers[name] for name in self.coordinate_buffers}
        super()._apply(fn, recurse)
        for name, buffer in buffers.items():
            self._buffers[name] = buffer.to(self._buffers[name].device)
        return self

    def point_weights(self, query: Tensor, dtype: torch.dtype) -> Tensor:
        logits = self.attention_weights(query).unflatten(-1, (self.n_heads, self.n_points))
        return logits.softmax(dim=-1, dtype=dtype)

    def _sample_chunk(self, values: Tensor, centers: Tensor, query: Tensor, weights: Tensor) -> Tensor:
        offsets = self.offsets_in_key_pixels(query, values.dtype)
        key_h, key_w = values.shape[-2:]
        return sample_points(values, centers, offsets / offsets.new_tensor((key_w, key_h)), weights)

    def forward(self, features: list[Tensor]) -> Tensor:
        # The native YAML parser tracks the last input's channels for this layer.
        key_feature, query_feature = features
        batch, channels, height, width = query_feature.shape
        key_h, key_w = key_feature.shape[-2:]
        query = self.query_norm(self.query_conv(query_feature).flatten(2).transpose(1, 2))
        key = self.key_conv(self.key_projection(key_feature)).flatten(2).transpose(1, 2)
        value = self.value_proj(self.key_norm(key))
        sample_dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        weights = self.point_weights(query, sample_dtype)
        centers = query_centers(height, width, device=query.device, dtype=sample_dtype)
        values = value.reshape(batch, key_h, key_w, self.n_heads, channels // self.n_heads)
        values = values.permute(0, 3, 4, 1, 2).contiguous().to(sample_dtype)

        # During training, recompute sampled values in backward instead of retaining every chunk.
        use_checkpoint = self.training and torch.is_grad_enabled() and len(centers) > self.chunk_size
        chunks = []
        for start in range(0, len(centers), self.chunk_size):
            stop = start + self.chunk_size
            chunk = (values, centers[start:stop], query[:, start:stop], weights[:, start:stop])
            if use_checkpoint:
                sampled = checkpoint(self._sample_chunk, *chunk, use_reentrant=False, preserve_rng_state=False)
            else:
                sampled = self._sample_chunk(*chunk)
            chunks.append(sampled.to(query.dtype))
        attention = self.output_proj(torch.cat(chunks, dim=1))
        fused = self.out_norm(query + query * attention)
        return fused.transpose(1, 2).reshape(batch, channels, height, width)


class SFS(_CrossScaleSampling):
    """Original spiral SFS, including the shared offsets used by existing checkpoints."""

    def __init__(
        self, query_channels: int, key_channels: int, n_heads: int = 8, n_points: int = 4,
        n_levels: int = 1, base_radius: float = 1.0, radius_step: float = 1.0, chunk_size: int = 1024,
    ) -> None:
        super().__init__(query_channels, key_channels, n_heads, n_points, n_levels, chunk_size)
        self.shared_offsets_residual = nn.Parameter(torch.zeros(n_heads, n_points, 2))
        self.register_buffer("offset_base", generate_structured_grid(n_heads, n_points, n_levels, base_radius, radius_step))

    def offsets_in_key_pixels(self, _query: Tensor, dtype: torch.dtype) -> Tensor:
        return self.offset_base[:, 0].to(dtype) + self.shared_offsets_residual.to(dtype)


class SnakeSFS(_CrossScaleSampling):
    """Predict independent, center-anchored snake trajectories from Query tokens."""

    coordinate_buffers = ("offset_base", "offset_normals")

    def __init__(
        self, query_channels: int, key_channels: int, n_heads: int = 8, n_points: int = 5,
        directions: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0),
        spacing: float = 1.0, max_step_offset: float = 1.0, chunk_size: int = 1024,
    ) -> None:
        if n_points < 3:
            raise ValueError("Snake-SFS needs a center and at least one point on each side")
        if not directions or not all(math.isfinite(angle) for angle in directions):
            raise ValueError("Snake-SFS directions must be nonempty, finite angles in degrees")
        if not (0 < spacing < math.inf and 0 <= max_step_offset < math.inf):
            raise ValueError("Snake-SFS needs positive spacing and a finite, nonnegative step limit")
        super().__init__(query_channels, key_channels, n_heads, n_points, chunk_size=chunk_size)
        self.center = (n_points - 1) // 2
        self.directions = tuple(directions[head % len(directions)] for head in range(n_heads))
        self.spacing = spacing
        self.max_step_offset = max_step_offset
        angles = torch.deg2rad(torch.tensor(self.directions, dtype=torch.float64))
        cos, sin = angles.cos(), angles.sin()
        tangents = torch.stack((cos, sin), dim=-1)
        steps = (torch.arange(n_points, dtype=torch.float64) - self.center) * spacing
        self.register_buffer("offset_base", (tangents[:, None] * steps[None, :, None]).float())
        self.register_buffer("offset_normals", torch.stack((-sin, cos), dim=-1).float())
        self.step_offsets = nn.Linear(query_channels, n_heads * (n_points - 1))
        nn.init.zeros_(self.step_offsets.weight)
        nn.init.zeros_(self.step_offsets.bias)

    def offsets_in_key_pixels(self, query: Tensor, dtype: torch.dtype) -> Tensor:
        """Return B×Q×heads×points×2 offsets before Key-resolution normalization."""
        steps = self.step_offsets(query).unflatten(-1, (self.n_heads, self.n_points - 1))
        steps = steps.to(dtype).tanh() * self.max_step_offset
        left = steps[..., :self.center].flip(-1).cumsum(-1).flip(-1)
        right = steps[..., self.center:].cumsum(-1)
        displacement = torch.cat((left, torch.zeros_like(steps[..., :1]), right), dim=-1)
        normal = self.offset_normals.to(dtype)[:, None, :]
        return self.offset_base.to(dtype) + displacement.unsqueeze(-1) * normal
