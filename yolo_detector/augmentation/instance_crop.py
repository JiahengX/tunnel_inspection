"""Instance-centered crop helpers for YOLO labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


@dataclass(frozen=True)
class Box:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(self.x2 - self.x1, 0.0) * max(self.y2 - self.y1, 0.0)


@dataclass(frozen=True)
class Instance:
    image_path: Path
    boxes: list[Box]
    box: Box
    bucket: str


def find_images(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def read_boxes(label_path: Path, width: int, height: int) -> list[Box]:
    if not label_path.exists():
        return []
    boxes: list[Box] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        boxes.append(
            Box(
                class_id,
                (cx - bw / 2.0) * width,
                (cy - bh / 2.0) * height,
                (cx + bw / 2.0) * width,
                (cy + bh / 2.0) * height,
            )
        )
    return boxes


def write_boxes(label_path: Path, boxes: list[Box], width: int, height: int) -> None:
    lines = []
    for box in boxes:
        bw = max(box.x2 - box.x1, 0.0)
        bh = max(box.y2 - box.y1, 0.0)
        if bw < 1.0 or bh < 1.0:
            continue
        cx = (box.x1 + box.x2) / 2.0 / width
        cy = (box.y1 + box.y2) / 2.0 / height
        lines.append(f"{box.class_id} {cx:.8f} {cy:.8f} {bw / width:.8f} {bh / height:.8f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def assign_size_buckets(items: list[tuple[Path, list[Box], Box]], class_ids: tuple[int, ...]) -> list[Instance]:
    instances: list[Instance] = []
    for class_id in class_ids:
        class_items = sorted([item for item in items if item[2].class_id == class_id], key=lambda item: (item[2].area, item[0].name))
        count = len(class_items)
        for rank, item in enumerate(class_items):
            bucket = "small" if rank < count // 3 else "medium" if rank < (2 * count) // 3 else "large"
            instances.append(Instance(*item, bucket=bucket))
    return instances


def collect_instances(dataset_dir: Path, split: str, class_ids: tuple[int, ...]) -> list[Instance]:
    items: list[tuple[Path, list[Box], Box]] = []
    for image_path in find_images(dataset_dir / "images" / split):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        boxes = read_boxes(dataset_dir / "labels" / split / f"{image_path.stem}.txt", width, height)
        for box in boxes:
            if box.class_id in class_ids and box.area > 0:
                items.append((image_path, boxes, box))
    return assign_size_buckets(items, class_ids)


def crop_instance(
    image: np.ndarray,
    boxes: list[Box],
    focus: Box,
    crop_context: float,
    min_crop_size: int,
    min_visible_ratio: float,
) -> tuple[np.ndarray, list[Box]]:
    """Crop around one target and keep all visible boxes inside the crop."""
    height, width = image.shape[:2]
    crop_w = max(min_crop_size, int((focus.x2 - focus.x1) * (1.0 + crop_context)))
    crop_h = max(min_crop_size, int((focus.y2 - focus.y1) * (1.0 + crop_context)))
    cx = (focus.x1 + focus.x2) / 2.0
    cy = (focus.y1 + focus.y2) / 2.0
    x1 = int(np.clip(cx - crop_w / 2.0, 0, max(width - crop_w, 0)))
    y1 = int(np.clip(cy - crop_h / 2.0, 0, max(height - crop_h, 0)))
    x2 = min(x1 + crop_w, width)
    y2 = min(y1 + crop_h, height)

    crop = image[y1:y2, x1:x2].copy()
    crop_boxes: list[Box] = []
    for box in boxes:
        ix1, iy1 = max(box.x1, x1), max(box.y1, y1)
        ix2, iy2 = min(box.x2, x2), min(box.y2, y2)
        visible = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
        if visible > 0 and visible / max(box.area, 1e-6) >= min_visible_ratio:
            crop_boxes.append(Box(box.class_id, ix1 - x1, iy1 - y1, ix2 - x1, iy2 - y1))
    return crop, crop_boxes

