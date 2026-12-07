#!/usr/bin/env python3
"""Validate the three-class original and augmented YOLO datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.dataset_config import (
    AUGMENTED_DATASET_DIR,
    CLASS_NAMES,
    ORIGINAL_DATASET_DIR,
    SOURCE_SPLIT_DIR,
    SPLITS,
    read_class_names,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VALID_CLASS_IDS = range(len(CLASS_NAMES))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split_dir", type=Path, default=SOURCE_SPLIT_DIR)
    parser.add_argument("--original_dir", type=Path, default=ORIGINAL_DATASET_DIR)
    parser.add_argument("--augmented_dir", type=Path, default=AUGMENTED_DATASET_DIR)
    return parser.parse_args()


def image_files(dataset_dir: Path, split: str) -> dict[str, Path]:
    image_dir = dataset_dir / "images" / split
    files = {}
    for path in image_dir.iterdir():
        if path.suffix.lower() in IMAGE_SUFFIXES:
            if not path.is_file():
                raise ValueError(f"Missing image or broken image symlink: {path}")
            files[path.name] = path
    return files


def label_files(dataset_dir: Path, split: str) -> dict[str, Path]:
    label_dir = dataset_dir / "labels" / split
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Missing label directory: {label_dir}")
    return {path.stem: path for path in label_dir.glob("*.txt")}


def validate_labels(paths: list[Path]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{path}:{line_number}: expected 5 YOLO fields, got {len(parts)}")
            try:
                class_id = int(parts[0])
                cx, cy, width, height = map(float, parts[1:])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid numeric value") from exc
            if class_id not in VALID_CLASS_IDS:
                raise ValueError(f"{path}:{line_number}: unexpected class id {class_id}")
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < width <= 1.0 and 0.0 < height <= 1.0):
                raise ValueError(f"{path}:{line_number}: invalid normalized bbox {parts[1:]}")
            if cx - width / 2 < -1e-6 or cy - height / 2 < -1e-6:
                raise ValueError(f"{path}:{line_number}: bbox starts outside image")
            if cx + width / 2 > 1.0 + 1e-6 or cy + height / 2 > 1.0 + 1e-6:
                raise ValueError(f"{path}:{line_number}: bbox ends outside image")
            counts[class_id] += 1
    return counts


def expected_split_stems(split_dir: Path, split: str) -> set[str]:
    split_file = split_dir / f"{split}.txt"
    entries = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(entries) != len(set(entries)):
        raise ValueError(f"{split_file}: duplicate split entries")
    return set(entries)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(original_dir: Path, augmented_dir: Path, split_dir: Path) -> dict[str, dict]:
    read_class_names(original_dir)
    read_class_names(augmented_dir)
    report = {}

    for split in SPLITS:
        original_images = image_files(original_dir, split)
        augmented_images = image_files(augmented_dir, split)
        original_labels = label_files(original_dir, split)
        augmented_labels = label_files(augmented_dir, split)
        expected_stems = expected_split_stems(split_dir, split)
        original_stems = {Path(name).stem for name in original_images}
        augmented_stems = {Path(name).stem for name in augmented_images}

        if original_stems != expected_stems or len(original_images) != len(expected_stems):
            missing = sorted(expected_stems - original_stems)
            extra = sorted(original_stems - expected_stems)
            raise ValueError(f"{split}: original images differ from split; missing={missing[:10]}, extra={extra[:10]}")
        if set(original_labels) != original_stems:
            raise ValueError(f"{split}: original image/label stems do not match")
        if set(augmented_labels) != augmented_stems or len(augmented_images) != len(augmented_stems):
            raise ValueError(f"{split}: augmented image/label stems do not match")
        if not original_images.keys() <= augmented_images.keys():
            raise ValueError(f"{split}: augmented dataset is missing original images")
        if split != "train" and original_images.keys() != augmented_images.keys():
            raise ValueError(f"{split}: image set changed; val/test must not be augmented")

        for name, original_path in original_images.items():
            augmented_path = augmented_images[name]
            if not original_path.samefile(augmented_path) and sha256(original_path) != sha256(augmented_path):
                raise ValueError(f"{split}: image content changed for {name}")
        for stem, original_path in original_labels.items():
            if original_path.read_bytes() != augmented_labels[stem].read_bytes():
                raise ValueError(f"{split}: label changed for {stem}")

        original_box_counts = validate_labels(list(original_labels.values()))
        augmented_box_counts = validate_labels(list(augmented_labels.values()))
        report[split] = {
            "split_images": len(expected_stems),
            "original_images": len(original_images),
            "augmented_images": len(augmented_images),
            "original_boxes": {str(class_id): original_box_counts[class_id] for class_id in VALID_CLASS_IDS},
            "augmented_boxes": {str(class_id): augmented_box_counts[class_id] for class_id in VALID_CLASS_IDS},
        }
        if split == "train":
            report[split]["generated_images"] = len(augmented_images) - len(original_images)

    return report


def main() -> int:
    args = parse_args()
    try:
        report = validate_dataset(
            args.original_dir,
            args.augmented_dir,
            args.split_dir,
        )
    except (OSError, ValueError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Validation passed: dataset structure, labels, splits, and original images are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
