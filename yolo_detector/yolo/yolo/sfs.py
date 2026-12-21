"""Single-level snake and spatially routed mixed sampling for the YOLO FPN.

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


def query_centers(height: int, width: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    rows = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    cols = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    y, x = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2)


def sample_points(values: Tensor, centers: Tensor, offsets: Tensor, weights: Tensor) -> Tensor:
    """Sample per-Query normalized (x, y) offsets."""
    batch, heads, channels, height, width = values.shape
    queries, points = centers.shape[0], offsets.shape[-2]
    locations = centers[None, :, None, None, :] + offsets
    grid = (2 * locations - 1).transpose(1, 2)
    grid = grid.reshape(batch * heads, queries, points, 2)
    sampled = F.grid_sample(
        values.reshape(batch * heads, channels, height, width), grid,
        mode="bilinear", padding_mode="zeros", align_corners=False,
    )
    weights = weights.transpose(1, 2).reshape(batch * heads, 1, queries, points)
    pooled = (sampled * weights).sum(dim=-1)
    return pooled.reshape(batch, heads * channels, queries).transpose(1, 2)


class SnakeSFS(nn.Module):
    """Fuse FPN inputs with independent, center-anchored Query trajectories."""

    coordinate_buffers = ("offset_base", "offset_normals")

    @property
    def snake_heads(self) -> int:
        return self.n_heads

    def __init__(
        self, query_channels: int, key_channels: int, n_heads: int = 8, n_points: int = 5,
        directions: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0),
        spacing: float = 1.0, max_step_offset: float = 1.0, chunk_size: int = 1024,
    ) -> None:
        super().__init__()
        if n_heads <= 0 or query_channels % n_heads or chunk_size <= 0:
            raise ValueError("Snake-SFS requires positive heads/chunk size and channels divisible by heads")
        if n_points < 3:
            raise ValueError("Snake-SFS needs a center and at least one point on each side")
        if not directions or not all(math.isfinite(angle) for angle in directions):
            raise ValueError("Snake-SFS directions must be nonempty, finite angles in degrees")
        if not (0 < spacing < math.inf and 0 <= max_step_offset < math.inf):
            raise ValueError("Snake-SFS needs positive spacing and a finite, nonnegative step limit")
        self.n_heads = n_heads
        self.n_points = n_points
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

        self.center = (n_points - 1) // 2
        self.directions = tuple(directions[head % len(directions)] for head in range(self.snake_heads))
        self.spacing = spacing
        self.max_step_offset = max_step_offset
        angles = torch.deg2rad(torch.tensor(self.directions, dtype=torch.float64))
        cos, sin = angles.cos(), angles.sin()
        tangents = torch.stack((cos, sin), dim=-1)
        steps = (torch.arange(n_points, dtype=torch.float64) - self.center) * spacing
        self.register_buffer("offset_base", (tangents[:, None] * steps[None, :, None]).float())
        self.register_buffer("offset_normals", torch.stack((-sin, cos), dim=-1).float())
        self.step_offsets = nn.Linear(query_channels, self.snake_heads * (n_points - 1))
        nn.init.zeros_(self.step_offsets.weight)
        nn.init.zeros_(self.step_offsets.bias)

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

    def offsets_in_key_pixels(self, query: Tensor, dtype: torch.dtype) -> Tensor:
        """Return B×Q×heads×points×2 offsets before Key-resolution normalization."""
        steps = self.step_offsets(query).unflatten(-1, (self.snake_heads, self.n_points - 1))
        steps = steps.to(dtype).tanh() * self.max_step_offset
        left = steps[..., :self.center].flip(-1).cumsum(-1).flip(-1)
        right = steps[..., self.center:].cumsum(-1)
        displacement = torch.cat((left, torch.zeros_like(steps[..., :1]), right), dim=-1)
        normal = self.offset_normals.to(dtype)[:, None, :]
        return self.offset_base.to(dtype) + displacement.unsqueeze(-1) * normal

    def _sample_chunk(self, values: Tensor, centers: Tensor, query: Tensor, weights: Tensor) -> Tensor:
        offsets = self.offsets_in_key_pixels(query, values.dtype)
        key_h, key_w = values.shape[-2:]
        return sample_points(values, centers, offsets / offsets.new_tensor((key_w, key_h)), weights)

    def _route(self, sampled: Tensor, query_feature: Tensor) -> Tensor:
        return sampled

    def kv_sources(self, features):
        """Snake and Spiral sources in head order, also used by sampling diagnostics."""
        return features[0], features[0]

    def head_key_sizes(self, features):
        """Return (width, height) per head for pixel-space observers."""
        snake, spiral = self.kv_sources(features)
        return ([tuple(snake.shape[-2:][::-1])] * self.snake_heads
                + [tuple(spiral.shape[-2:][::-1])] * (self.n_heads - self.snake_heads))

    def _project_values(self, feature, heads=slice(None), key_bn=None):
        batch, _, height, width = feature.shape
        projected = self.key_projection(feature)
        if key_bn is None:
            embedded = self.key_conv(projected)
        else:
            embedded = self.key_conv[2](key_bn(self.key_conv[0](projected)))
        key = embedded.flatten(2).transpose(1, 2)
        value = self.value_proj(self.key_norm(key))
        dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        value = value.reshape(batch, height, width, self.n_heads, -1)
        return value[:, :, :, heads].permute(0, 3, 4, 1, 2).contiguous().to(dtype)

    def _values(self, features):
        return self._project_values(features[0])

    def forward(self, features: list[Tensor]) -> Tensor:
        query_feature = features[1]
        batch, channels, height, width = query_feature.shape
        query = self.query_norm(self.query_conv(query_feature).flatten(2).transpose(1, 2))
        values = self._values(features)
        sample_dtype = values[0].dtype if isinstance(values, tuple) else values.dtype
        weights = self.point_weights(query, sample_dtype)
        centers = query_centers(height, width, device=query.device, dtype=sample_dtype)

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
        attention = self.output_proj(self._route(torch.cat(chunks, dim=1), query_feature))
        fused = self.out_norm(query + query * attention)
        return fused.transpose(1, 2).reshape(batch, channels, height, width)


class ResidualSnakeSFS(nn.Module):
    """Add a zero-gated Snake-SFS correction to the original FPN concatenation."""

    sampling_class = SnakeSFS

    def __init__(self, query_channels: int, key_channels: int, *sampling_args) -> None:
        super().__init__()
        self.snake_sfs = self.sampling_class(query_channels, key_channels, *sampling_args)
        # Concat joins the upsampled key and the query after width scaling.
        self.proj = nn.Conv2d(query_channels, key_channels + query_channels, 1, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, features: list[Tensor]) -> Tensor:
        p3, p2, base = features
        residual = self.proj(self.snake_sfs([p3, p2]))
        return base + self.alpha * residual


class SpatialRouter(nn.Conv2d):
    """Per-position probabilities in Snake, Spiral order."""

    def __init__(self, channels: int) -> None:
        super().__init__(channels, 2, 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, query_feature: Tensor) -> Tensor:
        return super().forward(query_feature).softmax(dim=1, dtype=torch.float32)


class BranchAwareSpatialRouter(nn.Module):
    """Predict per-pixel group probabilities from pooled, unweighted head features."""

    def __init__(self, snake_channels=48, spiral_channels=16):
        super().__init__()

        def compress(channels):
            return nn.Sequential(nn.Conv2d(channels, 16, 1, bias=False), nn.BatchNorm2d(16))

        self.snake = compress(snake_channels)
        self.spiral = compress(spiral_channels)
        self.local = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(16), nn.SiLU())
        self.logits = nn.Conv2d(16, 2, 1)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, snake: Tensor, spiral: Tensor) -> Tensor:
        features = torch.cat((self.snake(snake), self.spiral(spiral)), dim=1)
        return self.logits(self.local(features)).softmax(dim=1, dtype=torch.float32)


ROUTER_TYPES = (SpatialRouter, BranchAwareSpatialRouter)


class DynamicMixedSFS(SnakeSFS):
    """Share embeddings and one grid_sample per chunk across both sampling groups."""

    # Full-module checkpoints saved before fixed scales lack the instance attributes.
    snake_scale = 1.0
    spiral_scale = 1.0
    coordinate_buffers = (*SnakeSFS.coordinate_buffers, "spiral_base")

    @property
    def snake_heads(self) -> int:
        return getattr(self, "_snake_heads", self.n_heads // 2)

    @property
    def spiral_heads(self) -> int:
        return self.n_heads - self.snake_heads

    def __init__(self, query_channels: int, key_channels: int, n_heads: int = 8, n_points: int = 5,
                 directions=(0., 45., 90., 135.), spacing=1., max_step_offset=1., chunk_size=1024,
                 snake_heads=4, branch_aware=False, snake_scale=1.0, spiral_scale=1.0):
        if n_heads != 8 or n_points != 5:
            raise ValueError("DynamicMixedSFS requires eight heads with five points")
        if not isinstance(snake_heads, int) or not 0 < snake_heads < n_heads:
            raise ValueError("Both sampling groups must contain at least one head")
        for scale in (snake_scale, spiral_scale):
            if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
                raise ValueError("Sampling scales must be positive and finite")
        self.snake_scale = float(snake_scale)
        self.spiral_scale = float(spiral_scale)
        self._snake_heads = snake_heads
        super().__init__(query_channels, key_channels, n_heads, n_points, directions,
                         spacing, max_step_offset, chunk_size)
        # Single-level generate_structured_grid from 44bc291, with local Spiral head indices.
        heads = torch.arange(self.spiral_heads, dtype=torch.float64)[:, None]
        points = torch.arange(n_points, dtype=torch.float64)[None, :]
        angle = math.tau * (heads / self.spiral_heads + points / n_points)
        radius = 1.0 + points
        grid = torch.stack((radius * angle.cos(), radius * angle.sin()), dim=-1).float()
        self.register_buffer("spiral_base", grid)
        # MuSGD orthogonalizes 2-D matrices. Store (head, point*xy) and restore xy at sampling.
        self.shared_offsets_residual = nn.Parameter(torch.zeros_like(grid.flatten(1)))
        if branch_aware:
            split = self.snake_heads * (query_channels // n_heads)
            self.router = BranchAwareSpatialRouter(split, query_channels - split)
        else:
            self.router = SpatialRouter(query_channels)

    def offsets_in_key_pixels(self, query: Tensor, dtype: torch.dtype) -> Tensor:
        snake = super().offsets_in_key_pixels(query, dtype)
        spiral = self.spiral_base.to(dtype) + self.shared_offsets_residual.view_as(self.spiral_base).to(dtype)
        # Scale the full Key-pixel vectors before normalization. Spiral is shared
        # across Queries, so multiply it before expanding the spatial dimensions.
        if self.snake_scale != 1.0:
            snake = snake * self.snake_scale
        if self.spiral_scale != 1.0:
            spiral = spiral * self.spiral_scale
        return torch.cat((snake, spiral.expand(*snake.shape[:2], -1, -1, -1)), dim=2)

    def _route(self, sampled: Tensor, query_feature: Tensor) -> Tensor:
        # Match the row-major Query order, then scale contiguous groups of heads.
        split = self.snake_heads * (sampled.shape[-1] // self.n_heads)
        snake, spiral = sampled.split((split, sampled.shape[-1] - split), dim=-1)
        if isinstance(self.router, BranchAwareSpatialRouter):
            # Chunks are already concatenated in row-major order. Restore both
            # axes before the 3x3 convolution so it can see across chunk seams.
            hw = query_feature.shape[-2:]
            gates = self.router(snake.transpose(1, 2).unflatten(2, hw),
                                spiral.transpose(1, 2).unflatten(2, hw))
        else:
            gates = self.router(query_feature)
        scales = (2 * gates.flatten(2).transpose(1, 2)).to(sampled.dtype)
        return torch.cat((snake * scales[..., :1], spiral * scales[..., 1:]), dim=-1)


class ResidualDynamicMixedSFS(ResidualSnakeSFS):
    sampling_class = DynamicMixedSFS


class DualSourceSFS(DynamicMixedSFS):
    """Shared P2 Query, P2 Snake heads and P3 Spiral heads with shared KV weights."""

    def kv_sources(self, features):
        p3, p2 = features
        return p2, p3

    def _values(self, features):
        p2, p3 = self.kv_sources(features)
        return (self._project_values(p2, slice(0, self.snake_heads)),
                self._project_values(p3, slice(self.snake_heads, None)))

    def _sample_chunk(self, values, centers, query, weights):
        offsets = self.offsets_in_key_pixels(query, values[0].dtype)
        groups = (self.snake_heads, self.spiral_heads)
        sampled = []
        for value, delta, attention in zip(values, offsets.split(groups, 2), weights.split(groups, 2)):
            height, width = value.shape[-2:]
            normalized = delta / delta.new_tensor((width, height))
            sampled.append(sample_points(value, centers, normalized, attention))
        return torch.cat(sampled, dim=-1)


class ResidualDualSourceSFS(ResidualDynamicMixedSFS):
    sampling_class = DualSourceSFS


class SeparateBNDualSourceSFS(DualSourceSFS):
    """Share Key convolution and projections, but normalize each source independently."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from copy import deepcopy

        # Keep the original Key BN for P2; only P3 gets new parameters/buffers.
        self.p3_key_bn = deepcopy(self.key_conv[1])

    def _values(self, features):
        p2, p3 = self.kv_sources(features)
        return (self._project_values(p2, slice(0, self.snake_heads)),
                self._project_values(p3, slice(self.snake_heads, None), key_bn=self.p3_key_bn))


class ResidualSeparateBNDualSourceSFS(ResidualDualSourceSFS):
    sampling_class = SeparateBNDualSourceSFS
