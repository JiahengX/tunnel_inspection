"""Low-frequency guided feature purification using a single Haar level."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def haar_dwt(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return LL and high bands (LH, HL, HH) with layout B,C,3,H',W'."""
    height, width = x.shape[-2:]
    if height % 2 or width % 2:
        x = F.pad(x, (0, width % 2, 0, height % 2))
    a, b = x[..., ::2, ::2], x[..., ::2, 1::2]
    c, d = x[..., 1::2, ::2], x[..., 1::2, 1::2]
    top_sum, bottom_sum = a + b, c + d
    top_diff, bottom_diff = a - b, c - d
    ll = (top_sum + bottom_sum) * 0.5
    lh = (top_sum - bottom_sum) * 0.5
    hl = (top_diff + bottom_diff) * 0.5
    hh = (top_diff - bottom_diff) * 0.5
    return ll, torch.stack((lh, hl, hh), dim=2)


def haar_idwt(ll: Tensor, high: Tensor, output_size: tuple[int, int]) -> Tensor:
    """Reconstruct using the same band order and crop the original zero pad."""
    lh, hl, hh = high.unbind(dim=2)
    top_sum, bottom_sum = ll + lh, ll - lh
    top_diff, bottom_diff = hl + hh, hl - hh
    pixels = torch.stack(
        (
            (top_sum + top_diff) * 0.5,
            (top_sum - top_diff) * 0.5,
            (bottom_sum + bottom_diff) * 0.5,
            (bottom_sum - bottom_diff) * 0.5,
        ),
        dim=2,
    )
    height, width = output_size
    return F.pixel_shuffle(pixels.flatten(1, 2), 2)[..., :height, :width]


class SpatialAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, ll: Tensor) -> Tensor:
        pooled = torch.cat((ll.mean(dim=1, keepdim=True), ll.max(dim=1, keepdim=True).values), dim=1)
        return self.conv(pooled.to(self.conv.weight.dtype)).sigmoid()


class LearnableGaussianFilter(nn.Module):
    """One learned 3×3 kernel shared by all channels and high-frequency bands."""

    def __init__(self) -> None:
        super().__init__()
        self.sigma = nn.Parameter(torch.ones(()))
        axis = torch.arange(-1, 2, dtype=torch.float32).square()
        self.register_buffer("distance_squared", axis[:, None] + axis[None, :], persistent=False)

    def forward(self, high: Tensor) -> Tensor:
        flat_high = high.flatten(1, 2)
        channels = flat_high.shape[1]
        variance = self.sigma.to(high.dtype).square().clamp_min(1e-6)
        kernel = (-self.distance_squared.to(high.dtype) / (2 * variance)).exp()
        weight = (kernel / kernel.sum()).reshape(1, 1, 3, 3).expand(channels, 1, 3, 3)
        padded = F.pad(flat_high, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(padded, weight.to(high.dtype), groups=channels).reshape_as(high)


class LFP(nn.Module):
    """Purify high-frequency features and preserve the lateral tensor shape."""

    def __init__(self, gate: float = 0.5) -> None:
        super().__init__()
        self.attention = SpatialAttention()
        self.gaussian = LearnableGaussianFilter()
        self.gate = gate

    def forward(self, x: Tensor) -> Tensor:
        # Haar arithmetic and the Gaussian kernel stay in FP32 for AMP inputs.
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        ll, high = haar_dwt(work)
        attention = self.attention(ll).to(work.dtype)
        high = high * attention.unsqueeze(2)
        smoothed = self.gaussian(high).to(work.dtype)
        purified = torch.where(high.abs() < self.gate, smoothed, high)
        return haar_idwt(ll, purified, x.shape[-2:]).to(x.dtype)
