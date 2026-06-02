"""Binary segmentation metrics used by decoder fine-tuning."""

from __future__ import annotations

import numpy as np
import torch


def binary_metrics_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.0,
) -> dict[str, float]:
    """Compute IoU, Dice, precision, and recall from binary logits."""
    pred = (logits.detach() > threshold).bool()
    target = targets.detach().bool()

    intersection = torch.logical_and(pred, target).sum().float()
    union = torch.logical_or(pred, target).sum().float()
    pred_sum = pred.sum().float()
    target_sum = target.sum().float()

    iou = intersection / union.clamp_min(1.0)
    dice = (2.0 * intersection) / (pred_sum + target_sum).clamp_min(1.0)
    precision = intersection / pred_sum.clamp_min(1.0)
    recall = intersection / target_sum.clamp_min(1.0)
    return {
        "iou": float(iou.item()),
        "dice": float(dice.item()),
        "precision": float(precision.item()),
        "recall": float(recall.item()),
    }


def binary_metrics_from_masks(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Compute IoU, Dice, precision, and recall from binary numpy masks."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    intersection = np.logical_and(pred, gt).sum(dtype=np.float64)
    union = np.logical_or(pred, gt).sum(dtype=np.float64)
    pred_sum = pred.sum(dtype=np.float64)
    gt_sum = gt.sum(dtype=np.float64)

    return {
        "iou": float(intersection / union) if union else 0.0,
        "dice": float((2.0 * intersection) / (pred_sum + gt_sum))
        if pred_sum + gt_sum
        else 0.0,
        "precision": float(intersection / pred_sum) if pred_sum else 0.0,
        "recall": float(intersection / gt_sum) if gt_sum else 0.0,
    }

