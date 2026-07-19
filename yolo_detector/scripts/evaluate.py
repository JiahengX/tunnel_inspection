#!/usr/bin/env python3
"""Evaluate YOLO detector on the configured validation split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.yolo.evaluator import YOLOEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO tunnel defect detector.")
    parser.add_argument("--config", type=Path, default=Path("yolo_detector/configs/yolo.yaml"))
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {key: value for key, value in vars(args).items() if key != "config" and value is not None}
    YOLOEvaluator(args.config).evaluate(**overrides)


if __name__ == "__main__":
    main()
