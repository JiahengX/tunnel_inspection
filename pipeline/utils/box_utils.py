"""Box utilities using original image xyxy coordinates."""

from __future__ import annotations

import numpy as np


def clip_box(box_xyxy, image_width: int, image_height: int) -> np.ndarray:
    box = np.asarray(box_xyxy, dtype=np.float32).copy()
    box[[0, 2]] = np.clip(box[[0, 2]], 0, image_width - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, image_height - 1)
    return box


def expand_box(
    box_xyxy,
    image_width: int,
    image_height: int,
    padding_ratio: float = 0.05,
    min_padding: float = 4.0,
) -> np.ndarray:
    box = np.asarray(box_xyxy, dtype=np.float32)
    x1, y1, x2, y2 = box.tolist()
    width = max(x2 - x1, 0.0)
    height = max(y2 - y1, 0.0)
    pad_x = max(width * padding_ratio, min_padding)
    pad_y = max(height * padding_ratio, min_padding)
    return clip_box([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y], image_width, image_height)


def is_valid_box(box_xyxy, min_size: float = 2.0) -> bool:
    x1, y1, x2, y2 = np.asarray(box_xyxy, dtype=np.float32).tolist()
    return (x2 - x1) >= min_size and (y2 - y1) >= min_size

