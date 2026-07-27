"""Lightweight crop-level image and box augmentation."""

from __future__ import annotations

import random

import cv2
import numpy as np

from yolo_detector.augmentation.instance_crop import Box


def transform_boxes(boxes: list[Box], matrix: np.ndarray, width: int, height: int) -> list[Box]:
    output: list[Box] = []
    for index, box in enumerate(boxes):
        corners = np.array([[box.x1, box.y1, 1], [box.x2, box.y1, 1], [box.x2, box.y2, 1], [box.x1, box.y2, 1]])
        points = corners @ matrix.T
        x1, y1 = points[:, 0].min(), points[:, 1].min()
        x2, y2 = points[:, 0].max(), points[:, 1].max()
        x1, y1 = np.clip([x1, y1], [0, 0], [width - 1, height - 1])
        x2, y2 = np.clip([x2, y2], [0, 0], [width - 1, height - 1])
        if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
            output.append(Box(box.class_id, float(x1), float(y1), float(x2), float(y2)))
        elif index == 0:
            return []
    return output


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    inv_gamma = 1.0 / max(gamma, 1e-6)
    table = np.array([((value / 255.0) ** inv_gamma) * 255 for value in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    enhanced_l = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def augment_crop(
    image: np.ndarray,
    boxes: list[Box],
    rotation: float,
    scale_min: float,
    scale_max: float,
    contrast_aug_prob: float = 0.5,
    clahe_prob: float = 0.3,
    gamma_min: float = 0.8,
    gamma_max: float = 1.2,
    contrast_alpha_min: float = 0.9,
    contrast_alpha_max: float = 1.35,
    brightness_beta: float = 12.0,
) -> tuple[np.ndarray, list[Box]]:
    """Apply flip, rotation, scale, and brightness/contrast changes."""
    height, width = image.shape[:2]
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        boxes = [Box(box.class_id, width - box.x2, box.y1, width - box.x1, box.y2) for box in boxes]

    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), random.uniform(-rotation, rotation), random.uniform(scale_min, scale_max))
    image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    boxes = transform_boxes(boxes, matrix, width, height)

    image = cv2.convertScaleAbs(
        image,
        alpha=random.uniform(contrast_alpha_min, contrast_alpha_max),
        beta=random.uniform(-brightness_beta, brightness_beta),
    )
    if random.random() < contrast_aug_prob:
        image = apply_gamma(image, random.uniform(gamma_min, gamma_max))
    if random.random() < clahe_prob:
        image = apply_clahe(image)
    return image, boxes
