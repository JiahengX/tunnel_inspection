"""Instance-centered crop helpers for YOLO labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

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


def find_images(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def clip_box(box: Box, width: int, height: int) -> Box | None:
    x1 = float(np.clip(box.x1, 0, width))
    y1 = float(np.clip(box.y1, 0, height))
    x2 = float(np.clip(box.x2, 0, width))
    y2 = float(np.clip(box.y2, 0, height))
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return Box(box.class_id, x1, y1, x2, y2)


def read_boxes(label_path: Path, width: int, height: int) -> list[Box]:
    if not label_path.exists():
        return []
    boxes: list[Box] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            class_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
        except ValueError:
            continue
        if bw <= 0 or bh <= 0:
            continue
        box = clip_box(
            Box(
                class_id,
                (cx - bw / 2.0) * width,
                (cy - bh / 2.0) * height,
                (cx + bw / 2.0) * width,
                (cy + bh / 2.0) * height,
            ),
            width,
            height,
        )
        if box is not None:
            boxes.append(box)
    return boxes


def write_boxes(label_path: Path, boxes: list[Box], width: int, height: int) -> None:
    lines = []
    for box in boxes:
        clipped = clip_box(box, width, height)
        if clipped is None:
            continue
        bw = clipped.x2 - clipped.x1
        bh = clipped.y2 - clipped.y1
        cx = (clipped.x1 + clipped.x2) / 2.0 / width
        cy = (clipped.y1 + clipped.y2) / 2.0 / height
        values = (cx, cy, bw / width, bh / height)
        if all(0.0 <= value <= 1.0 for value in values):
            lines.append(f"{clipped.class_id} {cx:.8f} {cy:.8f} {bw / width:.8f} {bh / height:.8f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def collect_instances(dataset_dir: Path, split: str, class_ids: tuple[int, ...]) -> list[Instance]:
    instances: list[Instance] = []
    for image_path in find_images(dataset_dir / "images" / split):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        boxes = read_boxes(dataset_dir / "labels" / split / f"{image_path.stem}.txt", width, height)
        for box in boxes:
            if box.class_id in class_ids and box.area > 0:
                instances.append(Instance(image_path, boxes, box))
    return instances


def visible_box(box: Box, crop_x1: int, crop_y1: int, crop_x2: int, crop_y2: int) -> tuple[Box | None, float]:
    ix1, iy1 = max(box.x1, crop_x1), max(box.y1, crop_y1)
    ix2, iy2 = min(box.x2, crop_x2), min(box.y2, crop_y2)
    visible = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    ratio = visible / max(box.area, 1e-6)
    if visible <= 0 or ix2 - ix1 < 1.0 or iy2 - iy1 < 1.0:
        return None, ratio
    return Box(box.class_id, ix1 - crop_x1, iy1 - crop_y1, ix2 - crop_x1, iy2 - crop_y1), ratio


def is_crop_acceptable(
    boxes: list[Box],
    crop_width: int,
    crop_height: int,
    max_distractor_area_ratio: float = 0.35,
    max_water_stain_area_ratio: float = 0.25,
    max_distractor_to_focus_ratio: float = 8.0,
    water_stain_class_id: int = 2,
    ignored_class_ids: tuple[int, ...] = (),
) -> bool:
    if not boxes:
        return False
    crop_area = max(float(crop_width * crop_height), 1.0)
    focus_area = max(boxes[0].area, 1.0)
    for box in boxes[1:]:
        if box.class_id in ignored_class_ids:
            continue
        area_ratio = box.area / crop_area
        if area_ratio > max_distractor_area_ratio:
            return False
        if box.class_id == water_stain_class_id and area_ratio > max_water_stain_area_ratio:
            return False
        if box.area / focus_area > max_distractor_to_focus_ratio:
            return False
    return True


def crop_instance(
    image: np.ndarray,
    boxes: list[Box],
    focus: Box,
    crop_scale: float,
    min_crop_size: int,
    min_visible_ratio: float,
    focus_min_visible_ratio: float = 0.9,
    center_jitter_ratio: float = 0.15,
    max_distractor_area_ratio: float = 0.35,
    max_water_stain_area_ratio: float = 0.25,
    max_distractor_to_focus_ratio: float = 8.0,
    max_attempts: int = 20,
    ignored_distractor_class_ids: tuple[int, ...] = (),
) -> tuple[np.ndarray, list[Box]] | None:
    """Crop around one target and keep all visible boxes inside the crop."""
    height, width = image.shape[:2]
    box_w = focus.x2 - focus.x1
    box_h = focus.y2 - focus.y1
    crop_size = int(round(max(min_crop_size, max(box_w, box_h) * crop_scale)))
    crop_size = min(crop_size, width, height)
    base_cx = (focus.x1 + focus.x2) / 2.0
    base_cy = (focus.y1 + focus.y2) / 2.0
    jitter = crop_size * center_jitter_ratio

    for _ in range(max_attempts):
        cx = base_cx + random.uniform(-jitter, jitter)
        cy = base_cy + random.uniform(-jitter, jitter)
        x1 = int(np.clip(round(cx - crop_size / 2.0), 0, max(width - crop_size, 0)))
        y1 = int(np.clip(round(cy - crop_size / 2.0), 0, max(height - crop_size, 0)))
        x2 = x1 + crop_size
        y2 = y1 + crop_size

        focus_crop_box, focus_ratio = visible_box(focus, x1, y1, x2, y2)
        if focus_crop_box is None or focus_ratio < focus_min_visible_ratio:
            continue

        crop_boxes = [focus_crop_box]
        for box in boxes:
            if box is focus:
                continue
            crop_box, ratio = visible_box(box, x1, y1, x2, y2)
            if crop_box is not None and ratio >= min_visible_ratio:
                crop_boxes.append(crop_box)
        if not is_crop_acceptable(
            crop_boxes,
            crop_size,
            crop_size,
            max_distractor_area_ratio,
            max_water_stain_area_ratio,
            max_distractor_to_focus_ratio,
            ignored_class_ids=ignored_distractor_class_ids,
        ):
            continue
        return image[y1:y2, x1:x2].copy(), crop_boxes

    return None
