"""Typed data structures shared by the YOLO + SAM pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detection:
    box_xyxy: np.ndarray
    class_id: int
    class_name: str
    confidence: float


@dataclass
class ImageTask:
    image_id: str
    image_path: Path
    image_rgb: np.ndarray


@dataclass
class DetectionTask:
    image_id: str
    image_path: Path
    image_rgb: np.ndarray
    detections: list[Detection]


@dataclass
class Segmentation:
    box_xyxy: np.ndarray
    class_id: int
    class_name: str
    detection_confidence: float
    mask: np.ndarray
    sam_predicted_iou: float | None


@dataclass
class SegmentationResult:
    image_id: str
    image_path: Path
    image_shape: tuple[int, int]
    segments: list[Segmentation]
    timing: dict[str, float] = field(default_factory=dict)
    error: str | None = None

