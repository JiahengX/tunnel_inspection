#!/usr/bin/env python3
"""Train YOLO detector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.yolo.trainer import DEFAULT_CONFIG, YOLOTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO tunnel defect detector.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(DEFAULT_CONFIG),
    )
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--resume", type=Path, help="Resume the weighted experiment from its own unfinished last.pt")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--mosaic", type=float, default=None)
    parser.add_argument("--mixup", type=float, default=None)
    parser.add_argument("--copy_paste", type=float, default=None)
    parser.add_argument("--use_weighted_sampler", action="store_true")
    parser.add_argument("--weighted_sampler_reference_data", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {key: value for key, value in vars(args).items() if key != "config" and value is not None}
    if not args.use_weighted_sampler:
        overrides.pop("use_weighted_sampler", None)
    YOLOTrainer(args.config).train(**overrides)


if __name__ == "__main__":
    main()
