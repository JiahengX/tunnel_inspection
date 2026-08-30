"""Box utilities using original image xyxy coordinates."""

from __future__ import annotations

import numpy as np

from pipelines.vision.pipeline.schemas import Detection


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


def _box_area(box_xyxy) -> float:
    x1, y1, x2, y2 = np.asarray(box_xyxy, dtype=np.float32).tolist()
    return max(x2 - x1, 0.0) * max(y2 - y1, 0.0)


def _intersection_area(box_a, box_b) -> float:
    a = np.asarray(box_a, dtype=np.float32)
    b = np.asarray(box_b, dtype=np.float32)
    width = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    height = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    return width * height


def should_merge_boxes(
    box_a,
    box_b,
    containment_threshold: float,
    iou_threshold: float,
) -> bool:
    area_a = _box_area(box_a)
    area_b = _box_area(box_b)
    if area_a <= 0.0 or area_b <= 0.0:
        return False

    intersection = _intersection_area(box_a, box_b)
    smaller_coverage = intersection / min(area_a, area_b)
    union = area_a + area_b - intersection
    iou = intersection / union if union > 0.0 else 0.0
    return smaller_coverage >= containment_threshold or iou >= iou_threshold


def merge_duplicate_detections(
    detections: list[Detection],
    containment_threshold: float,
    iou_threshold: float,
) -> list[Detection]:
    """Merge connected groups of highly overlapping detections of the same class."""
    if not 0.0 <= containment_threshold <= 1.0:
        raise ValueError("containment_threshold must be between 0 and 1")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")

    parents = list(range(len(detections)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for left, det_a in enumerate(detections):
        for right in range(left + 1, len(detections)):
            det_b = detections[right]
            if det_a.class_id != det_b.class_id:
                continue
            if should_merge_boxes(
                det_a.box_xyxy,
                det_b.box_xyxy,
                containment_threshold,
                iou_threshold,
            ):
                union(left, right)

    groups: dict[int, list[Detection]] = {}
    for index, detection in enumerate(detections):
        groups.setdefault(find(index), []).append(detection)

    merged: list[Detection] = []
    for group in groups.values():
        boxes = np.stack([det.box_xyxy for det in group]).astype(np.float32)
        representative = max(group, key=lambda det: det.confidence)
        merged.append(
            Detection(
                box_xyxy=np.array(
                    [
                        boxes[:, 0].min(),
                        boxes[:, 1].min(),
                        boxes[:, 2].max(),
                        boxes[:, 3].max(),
                    ],
                    dtype=np.float32,
                ),
                class_id=representative.class_id,
                class_name=representative.class_name,
                confidence=representative.confidence,
            )
        )
    return merged
