"""Lightweight crop-level image and box augmentation."""

from __future__ import annotations

import random

import cv2
import numpy as np

from yolo_detector.augmentation.instance_crop import Box


def transform_boxes(boxes: list[Box], matrix: np.ndarray, width: int, height: int) -> list[Box]:
    output: list[Box] = []
    for box in boxes:
        corners = np.array([[box.x1, box.y1, 1], [box.x2, box.y1, 1], [box.x2, box.y2, 1], [box.x1, box.y2, 1]])
        points = corners @ matrix.T
        x1, y1 = points[:, 0].min(), points[:, 1].min()
        x2, y2 = points[:, 0].max(), points[:, 1].max()
        x1, y1 = np.clip([x1, y1], [0, 0], [width - 1, height - 1])
        x2, y2 = np.clip([x2, y2], [0, 0], [width - 1, height - 1])
        if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
            output.append(Box(box.class_id, float(x1), float(y1), float(x2), float(y2)))
    return output


def augment_crop(
    image: np.ndarray,
    boxes: list[Box],
    rotation: float,
    scale_min: float,
    scale_max: float,
) -> tuple[np.ndarray, list[Box]]:
    """Apply flip, rotation, scale, and brightness/contrast changes."""
    height, width = image.shape[:2]
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        boxes = [Box(box.class_id, width - box.x2, box.y1, width - box.x1, box.y2) for box in boxes]

    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), random.uniform(-rotation, rotation), random.uniform(scale_min, scale_max))
    image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    boxes = transform_boxes(boxes, matrix, width, height)

    image = cv2.convertScaleAbs(image, alpha=random.uniform(0.85, 1.15), beta=random.uniform(-16, 16))
    return image, boxes

