#!/usr/bin/env python3
"""Run synchronous YOLO + SAM inference on a folder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.vision.scripts.run_single import build_pipeline, resolve_path
from pipelines.vision.utils.image_utils import images_from_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synchronous YOLO + SAM inference on a folder.")
    parser.add_argument("--config", type=Path, default=Path("pipelines/vision/configs/pipeline.yaml"))
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--split_file", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/vision/sync"))
    parser.add_argument("--yolo_weights", type=Path, default=None)
    parser.add_argument("--sam_checkpoint", type=Path, default=None)
    parser.add_argument("--encoder_checkpoint", type=Path, default=None)
    parser.add_argument("--adapter_checkpoint", type=Path, default=None)
    parser.add_argument("--adapter_position", choices=("mlp", "block_end"), default=None)
    parser.add_argument("--adapter_layers", default=None)
    parser.add_argument("--adapter_bottleneck_dim", type=int, default=None)
    parser.add_argument("--train_target", choices=("adapter", "output_head"), default=None)
    parser.add_argument("--yolo_device", default=None)
    parser.add_argument("--sam_device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = images_from_split(resolve_path(args.input_dir), resolve_path(args.split_file))
    pipeline = build_pipeline(args)
    pipeline.process_images(images)
    print(f"Processed {len(images)} images. Saved YOLO + SAM results to {resolve_path(args.output_dir)}")


if __name__ == "__main__":
    main()
