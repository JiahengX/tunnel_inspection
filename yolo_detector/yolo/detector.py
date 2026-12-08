"""YOLO detector wrapper that returns clean xyxy detections."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from yolo_detector.yolo.model_loader import load_yolo


@dataclass(frozen=True)
class Detection:
    box_xyxy: np.ndarray
    class_id: int
    class_name: str
    confidence: float


def clip_box(box_xyxy: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    box = np.asarray(box_xyxy, dtype=np.float32).copy()
    box[[0, 2]] = np.clip(box[[0, 2]], 0, image_width - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, image_height - 1)
    return box


def expand_box(
    box_xyxy: np.ndarray,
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
    return clip_box(np.array([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y]), image_width, image_height)


def is_valid_box(box_xyxy: np.ndarray, min_size: float = 2.0) -> bool:
    x1, y1, x2, y2 = np.asarray(box_xyxy, dtype=np.float32).tolist()
    return (x2 - x1) >= min_size and (y2 - y1) >= min_size


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(min(ax2, bx2) - max(ax1, bx1), 0.0)
    inter_h = max(min(ay2, by2) - max(ay1, by1), 0.0)
    inter = inter_w * inter_h
    area_a = max(ax2 - ax1, 0.0) * max(ay2 - ay1, 0.0)
    area_b = max(bx2 - bx1, 0.0) * max(by2 - by1, 0.0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


class YOLODetector:
    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cuda:0",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        image_size: int = 1024,
        box_padding_ratio: float = 0.05,
        min_box_size: float = 2.0,
        min_padding: float = 4.0,
    ) -> None:
        self.model = load_yolo(weights_path)
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.box_padding_ratio = box_padding_ratio
        self.min_box_size = min_box_size
        self.min_padding = min_padding
        self.names = self.model.names

    def predict(self, image_rgb: np.ndarray) -> list[Detection]:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image shape [H, W, 3], got {image_rgb.shape}.")

        height, width = image_rgb.shape[:2]
        results = self.model.predict(
            image_rgb,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        detections: list[Detection] = []
        for xyxy, cls, conf in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
            box = clip_box(xyxy, width, height)
            box = expand_box(box, width, height, self.box_padding_ratio, self.min_padding)
            if not is_valid_box(box, self.min_box_size):
                continue

            class_id = int(cls)
            detections.append(
                Detection(
                    box_xyxy=box.astype(np.float32),
                    class_id=class_id,
                    class_name=str(self.names.get(class_id, class_id)),
                    confidence=float(conf),
                )
            )

        return self._deduplicate(detections)

    def _deduplicate(self, detections: list[Detection]) -> list[Detection]:
        kept: list[Detection] = []
        for det in sorted(detections, key=lambda item: item.confidence, reverse=True):
            duplicate = any(
                det.class_id == old.class_id and box_iou(det.box_xyxy, old.box_xyxy) >= self.iou_threshold
                for old in kept
            )
            if not duplicate:
                kept.append(det)
        return kept
