"""Minority-class crop mosaic helper."""

from __future__ import annotations

import random

import cv2
import numpy as np

from yolo_detector.augmentation.instance_crop import Box


def make_mosaic(crops: list[tuple[np.ndarray, list[Box]]], size: int = 640) -> tuple[np.ndarray, list[Box]]:
    """Place four minority crops into a fixed-size canvas."""
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    boxes_out: list[Box] = []
    slots = ((0, 0), (size // 2, 0), (0, size // 2), (size // 2, size // 2))
    for (crop, boxes), (x0, y0) in zip(crops, slots):
        tile = size // 2
        h, w = crop.shape[:2]
        scale = min(tile / max(w, 1), tile / max(h, 1)) * random.uniform(0.8, 1.0)
        nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        px = x0 + random.randint(0, max(tile - nw, 0))
        py = y0 + random.randint(0, max(tile - nh, 0))
        canvas[py : py + nh, px : px + nw] = resized
        for box in boxes:
            boxes_out.append(Box(box.class_id, px + box.x1 * scale, py + box.y1 * scale, px + box.x2 * scale, py + box.y2 * scale))
    return canvas, boxes_out

