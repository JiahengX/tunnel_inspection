#!/usr/bin/env python3
"""Convert LabelMe tunnel annotations to YOLO detection datasets."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from yolo_detector.dataset_config import (
    CLASS_NAMES,
    ORIGINAL_DATASET_DIR,
    SOURCE_DATA_DIR,
    SOURCE_SPLIT_DIR,
    SPLITS,
    write_data_yaml,
)


CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".JPEG", ".PNG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create YOLO train/val/test dataset from LabelMe annotations.")
    parser.add_argument("--data_dir", type=Path, default=SOURCE_DATA_DIR)
    parser.add_argument("--split_dir", type=Path, default=SOURCE_SPLIT_DIR)
    parser.add_argument("--output_dir", type=Path, default=ORIGINAL_DATASET_DIR)
    parser.add_argument("--copy_images", action="store_true", help="Copy images instead of creating symlinks.")
    return parser.parse_args()


def read_split(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def find_image(data_dir: Path, basename: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        image_path = data_dir / f"{basename}{suffix}"
        if image_path.exists():
            return image_path
    return None


def load_json(path: Path) -> dict | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        warnings.warn(f"Skip unreadable annotation {path}: {exc}", stacklevel=2)
        return None


def image_size(annotation: dict) -> tuple[int, int]:
    width = annotation.get("imageWidth")
    height = annotation.get("imageHeight")
    if not width or not height:
        raise ValueError("LabelMe json must contain imageWidth and imageHeight.")
    return int(width), int(height)


def shape_box(points: list[list[float]], width: int, height: int) -> tuple[float, float, float, float] | None:
    if len(points) < 2:
        return None
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    x1 = min(max(min(xs), 0.0), width - 1.0)
    y1 = min(max(min(ys), 0.0), height - 1.0)
    x2 = min(max(max(xs), 0.0), width - 1.0)
    y2 = min(max(max(ys), 0.0), height - 1.0)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def box_to_yolo(box: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    cx = x1 + box_w / 2.0
    cy = y1 + box_h / 2.0
    return cx / width, cy / height, box_w / width, box_h / height


def label_lines(annotation: dict, json_path: Path) -> list[str]:
    width, height = image_size(annotation)
    lines: list[str] = []

    for shape in annotation.get("shapes", []):
        label = shape.get("label")
        if label not in CLASS_TO_ID:
            continue
        box = shape_box(shape.get("points") or [], width, height)
        if box is None:
            warnings.warn(f"Ignore invalid box in {json_path}: label={label}", stacklevel=2)
            continue
        cx, cy, box_w, box_h = box_to_yolo(box, width, height)
        lines.append(f"{CLASS_TO_ID[label]} {cx:.8f} {cy:.8f} {box_w:.8f} {box_h:.8f}")
    return lines


def link_or_copy_image(src: Path, dst: Path, copy_images: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_images:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def ensure_directory(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)


def convert_split(split_name: str, args: argparse.Namespace) -> None:
    image_out = args.output_dir / "images" / split_name
    label_out = args.output_dir / "labels" / split_name
    ensure_directory(args.output_dir / "images")
    ensure_directory(args.output_dir / "labels")
    ensure_directory(image_out)
    ensure_directory(label_out)

    for basename in read_split(args.split_dir / f"{split_name}.txt"):
        image_path = find_image(args.data_dir, basename)
        json_path = args.data_dir / f"{basename}.json"
        if image_path is None:
            warnings.warn(f"Missing image for split item: {basename}", stacklevel=2)
            continue
        if not json_path.exists():
            warnings.warn(f"Missing annotation for split item: {basename}", stacklevel=2)
            continue

        annotation = load_json(json_path)
        if annotation is None:
            continue

        link_or_copy_image(image_path, image_out / image_path.name, args.copy_images)
        lines = label_lines(annotation, json_path)
        (label_out / f"{basename}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    args = parse_args()
    for source_dir in (args.data_dir, args.split_dir):
        if args.output_dir.resolve().is_relative_to(source_dir.resolve()):
            raise ValueError(f"Output directory must be outside the source directory: {source_dir}")
    for split_name in SPLITS:
        split_path = args.split_dir / f"{split_name}.txt"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file: {split_path}")
    for split_name in SPLITS:
        convert_split(split_name, args)
    write_data_yaml(args.output_dir)


if __name__ == "__main__":
    main()
