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


class SoftCLDiceLoss(nn.Module):
    """Differentiable clDice loss for thin and elongated binary masks."""

    def __init__(self, iterations: int = 10, smooth: float = 1.0) -> None:
        super().__init__()
        if iterations < 1:
            raise ValueError("iterations must be positive.")
        self.iterations = iterations
        self.smooth = smooth

    def soft_erode(self, masks: torch.Tensor) -> torch.Tensor:
        eroded_h = -F.max_pool2d(-masks, kernel_size=(3, 1), stride=1, padding=(1, 0))
        eroded_w = -F.max_pool2d(-masks, kernel_size=(1, 3), stride=1, padding=(0, 1))
        return torch.minimum(eroded_h, eroded_w)

    def soft_dilate(self, masks: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(masks, kernel_size=3, stride=1, padding=1)

    def soft_open(self, masks: torch.Tensor) -> torch.Tensor:
        return self.soft_dilate(self.soft_erode(masks))

    def soft_skeletonize(self, masks: torch.Tensor) -> torch.Tensor:
        masks = masks.float().clamp(0.0, 1.0)
        skeleton = F.relu(masks - self.soft_open(masks))
        eroded = masks
        for _ in range(self.iterations):
            eroded = self.soft_erode(eroded)
            opened = self.soft_open(eroded)
            delta = F.relu(eroded - opened)
            skeleton = skeleton + F.relu(delta - skeleton * delta)
        return skeleton.clamp(0.0, 1.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.float()
        pred_skeleton = self.soft_skeletonize(probs)
        target_skeleton = self.soft_skeletonize(targets)

        pred_flat = probs.flatten(1)
        target_flat = targets.flatten(1)
        pred_skeleton_flat = pred_skeleton.flatten(1)
        target_skeleton_flat = target_skeleton.flatten(1)

        tprec = ((pred_skeleton_flat * target_flat).sum(dim=1) + self.smooth) / (
            pred_skeleton_flat.sum(dim=1) + self.smooth
        )
        tsens = ((target_skeleton_flat * pred_flat).sum(dim=1) + self.smooth) / (
            target_skeleton_flat.sum(dim=1) + self.smooth
        )
        cldice = (2.0 * tprec * tsens + self.smooth) / (tprec + tsens + self.smooth)
        return 1.0 - cldice


class BoundaryLoss(nn.Module):
    """Narrow-band boundary loss based on per-instance signed distance maps.

    The loss is computed only near the GT boundary and averages foreground-side
    and background-side terms separately. This avoids letting large background
    regions dominate small/thin defects.
    """

    def __init__(self, band_width: float = 5.0, roi_padding: int = 16, eps: float = 1e-6) -> None:
        super().__init__()
        if band_width <= 0:
            raise ValueError("band_width must be positive.")
        if roi_padding < 0:
            raise ValueError("roi_padding must be non-negative.")
        self.band_width = float(band_width)
        self.roi_padding = int(roi_padding)
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        sdf, inside_weights, outside_weights = self._signed_distance_maps(targets, dtype=probs.dtype)
        loss_map = probs * sdf
        inside_loss = self._weighted_mean(loss_map, inside_weights)
        outside_loss = self._weighted_mean(loss_map, outside_weights)

        has_inside = inside_weights.flatten(1).sum(dim=1) > 0
        has_outside = outside_weights.flatten(1).sum(dim=1) > 0
        region_count = has_inside.float() + has_outside.float()
        loss = inside_loss * has_inside.float() + outside_loss * has_outside.float()
        return loss / region_count.clamp_min(1.0)

    def _weighted_mean(self, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        values = values.flatten(1)
        weights = weights.flatten(1)
        return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(self.eps)

    def _signed_distance_maps(
        self,
        targets: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        maps = []
        inside_weights = []
        outside_weights = []
        for target in targets.detach().cpu().numpy():
            mask = self._target_to_mask(target)
            if mask.max() == 0:
                maps.append(np.zeros_like(mask, dtype=np.float32))
                inside_weights.append(np.zeros_like(mask, dtype=np.float32))
                outside_weights.append(np.zeros_like(mask, dtype=np.float32))
                continue

            inside = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
            signed_distance = outside - inside
            sdf = np.clip(signed_distance, -self.band_width, self.band_width) / self.band_width
            roi = self._roi_mask(mask)
            boundary_band = (np.abs(signed_distance) <= self.band_width) & roi

            maps.append(sdf.astype(np.float32))
            inside_weights.append((boundary_band & (mask > 0)).astype(np.float32))
            outside_weights.append((boundary_band & (mask == 0)).astype(np.float32))

        tensors = [
            torch.from_numpy(np.stack(items, axis=0))[:, None, :, :].to(device=targets.device, dtype=dtype)
            for items in (maps, inside_weights, outside_weights)
        ]
        return tensors[0], tensors[1], tensors[2]

    def _target_to_mask(self, target: np.ndarray) -> np.ndarray:
        if target.ndim == 3 and target.shape[0] == 1:
            target = target[0]
        elif target.ndim != 2:
            raise ValueError(f"BoundaryLoss expects target shape [1, H, W] or [H, W], got {target.shape}.")
        return (target > 0.5).astype(np.uint8)

    def _roi_mask(self, mask: np.ndarray) -> np.ndarray:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return np.zeros_like(mask, dtype=bool)

        height, width = mask.shape
        x1 = max(int(xs.min()) - self.roi_padding, 0)
        x2 = min(int(xs.max()) + self.roi_padding + 1, width)
        y1 = max(int(ys.min()) - self.roi_padding, 0)
        y2 = min(int(ys.max()) + self.roi_padding + 1, height)

        roi = np.zeros_like(mask, dtype=bool)
        roi[y1:y2, x1:x2] = True
        return roi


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
        bce_reduction: str = "full",
        roi_padding: int = 16,
        cldice_weight: float = 0.0,
        cldice_iterations: int = 10,
    ) -> None:
        super().__init__()
        if bce_reduction not in {"full", "roi_balanced"}:
            raise ValueError(f"Unsupported bce_reduction: {bce_reduction}")
        if roi_padding < 0:
            raise ValueError("roi_padding must be non-negative.")
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.dice = InstanceDiceLoss()
        self.boundary = BoundaryLoss()
        self.boundary_weight = boundary_weight
        self.subgroup_weights = subgroup_weights or {}
        self.bce_reduction = bce_reduction
        self.roi_padding = int(roi_padding)
        self.cldice = SoftCLDiceLoss(iterations=cldice_iterations)
        self.cldice_weight = cldice_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        batch: list[dict] | None = None,
    ) -> torch.Tensor:
        pixel_bce = F.binary_cross_entropy_with_logits(
            logits,
            targets.float(),
            pos_weight=self.pos_weight.to(device=logits.device, dtype=logits.dtype),
            reduction="none",
        )
        if self.bce_reduction == "roi_balanced":
            bce = self._roi_balanced_bce(pixel_bce, targets)
        else:
            bce = pixel_bce.flatten(1).mean(dim=1)

        dice = self.dice(logits, targets)
        loss = bce + dice
        if self.boundary_weight != 0:
            loss = loss + self.boundary_weight * self.boundary(logits, targets)
        if self.cldice_weight != 0:
            loss = loss + self.cldice_weight * self.cldice(logits, targets)

        if self.subgroup_weights and batch is not None:
            weights = [
                self.subgroup_weights.get(str(sample.get("group_name")), 1.0)
                for sample in batch
            ]
            weight_tensor = torch.as_tensor(weights, device=logits.device, dtype=loss.dtype)
            loss = loss * weight_tensor

        return loss.mean()

    def _roi_balanced_bce(self, pixel_bce: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        losses = []
        for loss_map, target in zip(pixel_bce, targets):
            target_mask = target > 0.5
            foreground = target_mask
            roi = self._target_roi(target_mask)
            background = roi & ~foreground

            foreground_loss = self._masked_mean(loss_map, foreground)
            background_loss = self._masked_mean(loss_map, background)

            has_foreground = foreground.any()
            has_background = background.any()
            if has_foreground and has_background:
                losses.append(0.5 * (foreground_loss + background_loss))
            elif has_foreground:
                losses.append(foreground_loss)
            elif has_background:
                losses.append(background_loss)
            else:
                losses.append(loss_map.mean())
        return torch.stack(losses)

    def _masked_mean(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return values[mask].mean() if mask.any() else values.new_tensor(0.0)

    def _target_roi(self, target_mask: torch.Tensor) -> torch.Tensor:
        spatial_mask = target_mask.any(dim=0) if target_mask.ndim == 3 else target_mask
        if not spatial_mask.any():
            return torch.ones_like(target_mask, dtype=torch.bool)

        ys, xs = torch.where(spatial_mask)
        height, width = spatial_mask.shape
        y1 = max(int(ys.min().item()) - self.roi_padding, 0)
        y2 = min(int(ys.max().item()) + self.roi_padding + 1, height)
        x1 = max(int(xs.min().item()) - self.roi_padding, 0)
        x2 = min(int(xs.max().item()) + self.roi_padding + 1, width)

        roi_2d = torch.zeros_like(spatial_mask, dtype=torch.bool)
        roi_2d[y1:y2, x1:x2] = True
        return roi_2d.unsqueeze(0).expand_as(target_mask) if target_mask.ndim == 3 else roi_2d
