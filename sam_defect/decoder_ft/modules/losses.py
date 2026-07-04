"""Loss functions for single-instance SAM decoder fine-tuning."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DiceLoss(nn.Module):
    """Binary Dice loss computed from logits."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs = probs.flatten(1)
        targets = targets.float().flatten(1)
        intersection = (probs * targets).sum(dim=1)
        denominator = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class BCEWithDiceLoss(nn.Module):
    """BCEWithLogitsLoss + DiceLoss for binary defect segmentation."""

    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets.float()) + self.dice(logits, targets)


class BCEWithDiceContourLoss(nn.Module):
    """BCEWithLogitsLoss + DiceLoss + weighted morphology contour loss."""

    def __init__(self, contour_weight: float = 0.2, contour_kernel_size: int = 3) -> None:
        super().__init__()
        self.base = BCEWithDiceLoss()
        self.contour = MorphologyContourLoss(kernel_size=contour_kernel_size)
        self.contour_weight = contour_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.base(logits, targets) + self.contour_weight * self.contour(logits, targets)


class MorphologyContourLoss(nn.Module):
    """Contour loss based on differentiable morphology gradient.

    The contour map is approximated by dilation - erosion. This emphasizes
    boundary pixels and is useful as an auxiliary term for thin defects.
    """

    def __init__(self, kernel_size: int = 3, smooth: float = 1.0) -> None:
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd integer greater than or equal to 3.")
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.smooth = smooth

    def morphology_gradient(self, masks: torch.Tensor) -> torch.Tensor:
        masks = masks.float()
        dilated = F.max_pool2d(
            masks,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.padding,
        )
        eroded = -F.max_pool2d(
            -masks,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.padding,
        )
        return (dilated - eroded).clamp(min=0.0, max=1.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pred_contours = self.morphology_gradient(torch.sigmoid(logits))
        target_contours = self.morphology_gradient(targets.float())

        pred_contours = pred_contours.flatten(1)
        target_contours = target_contours.flatten(1)
        intersection = (pred_contours * target_contours).sum(dim=1)
        denominator = pred_contours.sum(dim=1) + target_contours.sum(dim=1)
        contour_dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - contour_dice.mean()
