#!/usr/bin/env python3
"""Build an augmented YOLO dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.augmentation.build_augmented_dataset import build_augmented_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create minority-class augmented YOLO dataset.")
    parser.add_argument("--input_dir", type=Path, default=Path("yolo_detector/datasets/original"))
    parser.add_argument("--output_dir", type=Path, default=Path("yolo_detector/datasets/augmented"))
    parser.add_argument("--crack_target", type=int, default=900)
    parser.add_argument("--spalling_target", type=int, default=700)
    parser.add_argument("--crop_scale", type=float, default=2.0)
    parser.add_argument("--min_crop_size", type=int, default=256)
    parser.add_argument("--rotation", type=float, default=10.0)
    parser.add_argument("--scale_min", type=float, default=0.9)
    parser.add_argument("--scale_max", type=float, default=1.1)
    parser.add_argument("--min_visible_ratio", type=float, default=0.5)
    parser.add_argument("--focus_min_visible_ratio", type=float, default=0.9)
    parser.add_argument("--center_jitter_ratio", type=float, default=0.15)
    parser.add_argument("--max_distractor_area_ratio", type=float, default=0.35)
    parser.add_argument("--max_water_stain_area_ratio", type=float, default=0.25)
    parser.add_argument("--max_distractor_to_focus_ratio", type=float, default=8.0)
    parser.add_argument("--contrast_aug_prob", type=float, default=0.5)
    parser.add_argument("--clahe_prob", type=float, default=0.3)
    parser.add_argument("--gamma_min", type=float, default=0.8)
    parser.add_argument("--gamma_max", type=float, default=1.2)
    parser.add_argument("--contrast_alpha_min", type=float, default=0.9)
    parser.add_argument("--contrast_alpha_max", type=float, default=1.35)
    parser.add_argument("--brightness_beta", type=float, default=12.0)
    parser.add_argument("--mosaic_count", type=int, default=0)
    parser.add_argument("--copy_images", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include_pipe",
        action="store_true",
        help="Preserve class 3 Pipe boxes without using them for augmentation sampling decisions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_augmented_dataset(**vars(args))


if __name__ == "__main__":
    main()
