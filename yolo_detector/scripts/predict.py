#!/usr/bin/env python3
"""Run YOLO detector on one image or a folder."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.yolo.detector import YOLODetector
from yolo_detector.yolo.trainer import load_yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict YOLO boxes for tunnel defect images.")
    parser.add_argument("--config", type=Path, default=Path("yolo_detector/configs/predict.yaml"))
    parser.add_argument("--model", type=Path, required=True, help="YOLO weights used for prediction.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("yolo_detector/outputs/results"))
    return parser.parse_args()


def iter_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(item for item in path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES)


def read_rgb(path: Path):
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    pred_cfg = cfg.get("predict", {})
    detector = YOLODetector(
        args.model,
        device=pred_cfg.get("device", "cuda:0"),
        conf_threshold=float(pred_cfg.get("conf", 0.25)),
        iou_threshold=float(pred_cfg.get("iou", 0.7)),
        image_size=int(pred_cfg.get("imgsz", 1024)),
        box_padding_ratio=float(pred_cfg.get("box_padding_ratio", 0.05)),
        min_box_size=float(pred_cfg.get("min_box_size", 2)),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in iter_images(args.input):
        detections = detector.predict(read_rgb(image_path))
        image_rows = []
        for idx, det in enumerate(detections):
            row = {
                "image": str(image_path),
                "instance_id": idx,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": det.confidence,
                "box_xyxy": det.box_xyxy.tolist(),
            }
            rows.append(row)
            image_rows.append(row)
        with (args.output_dir / f"{image_path.stem}.json").open("w", encoding="utf-8") as f:
            json.dump(image_rows, f, ensure_ascii=False, indent=2)

    with (args.output_dir / "detections.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("image", "instance_id", "class_id", "class_name", "confidence", "box_xyxy"))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
