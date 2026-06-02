"""Visualization helpers for decoder fine-tuning evaluation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def blend_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.38,
) -> np.ndarray:
    """Overlay a binary mask on an RGB image."""
    output = image.copy()
    mask_bool = mask.astype(bool)
    output[mask_bool] = (
        output[mask_bool] * (1.0 - alpha) + np.asarray(color) * alpha
    ).astype(np.uint8)
    return output


def save_overlay(
    image_rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    output_path: Path,
) -> None:
    """Save GT and prediction overlay as an RGB visualization."""
    vis = blend_mask(image_rgb, gt_mask, color=(0, 220, 60))
    vis = blend_mask(vis, pred_mask, color=(230, 40, 40))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
