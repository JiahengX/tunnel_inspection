"""Loss functions for single-instance SAM decoder fine-tuning."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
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


class InstanceDiceLoss(nn.Module):
    """Per-instance Dice loss computed from logits."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).flatten(1)
        targets = targets.float().flatten(1)
        intersection = (probs * targets).sum(dim=1)
        denominator = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice


class BoundaryLoss(nn.Module):
    """Boundary loss based on per-instance signed distance maps."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        sdf = self._signed_distance_maps(targets)
        return (probs.flatten(1) * sdf.flatten(1)).mean(dim=1)

    def _signed_distance_maps(self, targets: torch.Tensor) -> torch.Tensor:
        maps = []
        for target in targets.detach().cpu().numpy():
            mask = target.squeeze().astype(np.uint8)
            if mask.max() == 0:
                maps.append(np.zeros_like(mask, dtype=np.float32))
                continue

            inside = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
            sdf = outside - inside
            max_abs = float(np.abs(sdf).max())
            if max_abs > 0:
                sdf = sdf / max_abs
            maps.append(sdf.astype(np.float32))

        sdf_tensor = torch.from_numpy(np.stack(maps, axis=0))[:, None, :, :]
        return sdf_tensor.to(device=targets.device, dtype=targets.dtype)


def load_subgroup_loss_weights(
    csv_path: Path,
    prompt_type: str,
    alpha: float = 0.5,
    min_weight: float = 0.75,
    max_weight: float = 2.0,
) -> dict[str, float]:
    """Build subgroup loss weights from original SAM1 subgroup metrics."""
    metric_col = "Box IoU" if prompt_type == "box" else "Point IoU"
    rows: list[tuple[str, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            subgroup = str(row.get("Subgroup", "")).strip()
            value = str(row.get(metric_col, "")).strip()
            if not subgroup or not value:
                continue
            try:
                iou = float(value)
            except ValueError:
                continue
            if iou > 0:
                rows.append((subgroup, iou))

    if not rows:
        raise ValueError(f"No usable {metric_col} values found in {csv_path}")

    mean_iou = sum(iou for _, iou in rows) / len(rows)
    weights = {}
    for subgroup, iou in rows:
        weight = (mean_iou / iou) ** alpha
        weights[subgroup] = min(max(weight, min_weight), max_weight)
    return weights


class InstanceBCEDiceBoundaryLoss(nn.Module):
    """Per-instance BCE + Dice + Boundary loss with optional subgroup weights."""

    accepts_batch = True

    def __init__(
        self,
        pos_weight: float = 2.0,
        boundary_weight: float = 0.05,
        subgroup_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.dice = InstanceDiceLoss()
        self.boundary = BoundaryLoss()
        self.boundary_weight = boundary_weight
        self.subgroup_weights = subgroup_weights or {}

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        batch: list[dict] | None = None,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets.float(),
            pos_weight=self.pos_weight.to(device=logits.device, dtype=logits.dtype),
            reduction="none",
        ).flatten(1).mean(dim=1)
        dice = self.dice(logits, targets)
        loss = bce + dice
        if self.boundary_weight != 0:
            loss = loss + self.boundary_weight * self.boundary(logits, targets)

        if self.subgroup_weights and batch is not None:
            weights = [
                self.subgroup_weights.get(str(sample.get("group_name")), 1.0)
                for sample in batch
            ]
            weight_tensor = torch.as_tensor(weights, device=logits.device, dtype=loss.dtype)
            loss = loss * weight_tensor

        return loss.mean()
