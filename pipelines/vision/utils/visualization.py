"""Output writers for masks, JSON and visualizations."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

from pipelines.vision.pipeline.schemas import SegmentationResult


COLORS = (
    (255, 70, 70),
    (60, 180, 75),
    (0, 130, 255),
    (255, 180, 0),
    (180, 80, 255),
)


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def save_result_outputs(
    result: SegmentationResult,
    image_rgb: np.ndarray | None,
    output_dir: str | Path,
    save_masks: bool = True,
    save_visualization: bool = True,
    save_json: bool = True,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if save_masks and image_rgb is not None:
        mask_dir = output_dir / "masks" / result.image_id
        mask_dir.mkdir(parents=True, exist_ok=True)
        for idx, segment in enumerate(result.segments):
            mask_name = f"instance_{idx:03d}_{sanitize_name(segment.class_name)}.png"
            cv2.imwrite(str(mask_dir / mask_name), segment.mask.astype(np.uint8) * 255)

    if save_visualization and image_rgb is not None:
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        vis_rgb = draw_result(image_rgb, result)
        cv2.imwrite(str(vis_dir / f"{result.image_id}.jpg"), cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR))

    if save_json:
        json_dir = output_dir / "json"
        json_dir.mkdir(parents=True, exist_ok=True)
        with (json_dir / f"{result.image_id}.json").open("w", encoding="utf-8") as f:
            json.dump(result_to_json(result), f, ensure_ascii=False, indent=2)


def draw_result(image_rgb: np.ndarray, result: SegmentationResult, alpha: float = 0.35) -> np.ndarray:
    vis = image_rgb.copy()
    for idx, segment in enumerate(result.segments):
        color = np.asarray(COLORS[idx % len(COLORS)], dtype=np.uint8)
        mask = segment.mask.astype(bool)
        vis[mask] = (vis[mask] * (1.0 - alpha) + color * alpha).astype(np.uint8)

        x1, y1, x2, y2 = np.rint(segment.box_xyxy).astype(int).tolist()
        cv2.rectangle(vis, (x1, y1), (x2, y2), tuple(int(v) for v in color.tolist()), 2)
        label = f"{segment.class_name} {segment.detection_confidence:.2f}"
        cv2.putText(vis, label, (x1, max(y1 - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, tuple(int(v) for v in color.tolist()), 1)
    return vis


def result_to_json(result: SegmentationResult) -> dict:
    return {
        "image_id": result.image_id,
        "image_path": str(result.image_path),
        "image_shape": list(result.image_shape),
        "error": result.error,
        "timing": result.timing,
        "segments": [
            {
                "instance_id": idx,
                "class_id": segment.class_id,
                "class_name": segment.class_name,
                "confidence": segment.detection_confidence,
                "box_xyxy": [float(v) for v in segment.box_xyxy.tolist()],
                "sam_predicted_iou": segment.sam_predicted_iou,
                "mask_path": str(Path("masks") / result.image_id / f"instance_{idx:03d}_{sanitize_name(segment.class_name)}.png"),
            }
            for idx, segment in enumerate(result.segments)
        ],
    }
