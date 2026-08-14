"""YOLO detector wrapper for pipeline detections."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipelines.vision.pipeline.schemas import Detection
from pipelines.vision.utils.box_utils import clip_box, is_valid_box


class YOLOWrapper:
    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cuda:0",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        image_size: int = 1024,
        min_box_size: float = 2.0,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.min_box_size = min_box_size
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
        return detections
