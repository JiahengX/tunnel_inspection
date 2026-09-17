#!/usr/bin/env python3
"""Validate the four-class original and augmented YOLO datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
VALID_CLASS_IDS = {0, 1, 2, 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split_dir", type=Path, default=Path("data/current/splits_9c"))
    parser.add_argument("--original_dir", type=Path, default=Path("data/derived/yolo/original_4"))
    parser.add_argument("--augmented_dir", type=Path, default=Path("data/derived/yolo/augmented_4"))
    parser.add_argument(
        "--three_class_augmented_dir",
        type=Path,
        required=True,
        help="Three-class augmentation generated with the same inputs, settings, and seed.",
    )
    return parser.parse_args()


def image_files(dataset_dir: Path, split: str) -> dict[str, Path]:
    image_dir = dataset_dir / "images" / split
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")
    return {
        path.name: path
        for path in image_dir.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    }


def image_names(dataset_dir: Path, split: str) -> set[str]:
    return set(image_files(dataset_dir, split))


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


def expected_split_count(split_dir: Path, split: str) -> int:
    split_file = split_dir / f"{split}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing split file: {split_file}")
    return sum(bool(line.strip()) for line in split_file.read_text(encoding="utf-8").splitlines())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generated_image_paths(dataset_dir: Path, original_names: set[str]) -> dict[str, Path]:
    image_dir = dataset_dir / "images" / "train"
    images = {
        path.name: path
        for path in image_dir.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    }
    if not original_names.issubset(images):
        missing = sorted(original_names - set(images))
        raise ValueError(f"{dataset_dir}: missing {len(missing)} original train images")
    return {name: path for name, path in images.items() if name not in original_names}


def compare_generated_images(
    original_names: set[str],
    three_class_dir: Path,
    four_class_dir: Path,
) -> dict[str, int]:
    three_class = generated_image_paths(three_class_dir, original_names)
    four_class = generated_image_paths(four_class_dir, original_names)
    if set(three_class) != set(four_class):
        only_three = sorted(set(three_class) - set(four_class))
        only_four = sorted(set(four_class) - set(three_class))
        raise ValueError(
            "generated train image sets differ: "
            f"only_three_class={only_three[:10]}, only_four_class={only_four[:10]}"
        )

    mismatched = [
        name
        for name in sorted(three_class)
        if sha256(three_class[name]) != sha256(four_class[name])
    ]
    if mismatched:
        raise ValueError(f"SHA-256 differs for {len(mismatched)} generated images: {mismatched[:10]}")
    return {
        "generated_file_count": len(three_class),
        "sha256_match_count": len(three_class),
    }


def validate_dataset(
    original_dir: Path,
    augmented_dir: Path,
    split_dir: Path,
    three_class_augmented_dir: Path,
) -> dict:
    report: dict[str, dict] = {}
    original_images: dict[str, set[str]] = {}
    augmented_images: dict[str, set[str]] = {}
    original_labels: dict[str, dict[str, Path]] = {}
    augmented_labels: dict[str, dict[str, Path]] = {}

    for split in SPLITS:
        original_images[split] = image_names(original_dir, split)
        augmented_images[split] = image_names(augmented_dir, split)
        original_labels[split] = label_files(original_dir, split)
        augmented_labels[split] = label_files(augmented_dir, split)

        split_count = expected_split_count(split_dir, split)
        if len(original_images[split]) != split_count:
            raise ValueError(
                f"{split}: original image count {len(original_images[split])} != split count {split_count}"
            )
        if set(original_labels[split]) != {Path(name).stem for name in original_images[split]}:
            raise ValueError(f"{split}: original image/label stems do not match")
        if set(augmented_labels[split]) != {Path(name).stem for name in augmented_images[split]}:
            raise ValueError(f"{split}: augmented image/label stems do not match")

        original_box_counts = validate_labels(list(original_labels[split].values()))
        augmented_box_counts = validate_labels(list(augmented_labels[split].values()))
        report[split] = {
            "split_images": split_count,
            "original_images": len(original_images[split]),
            "augmented_images": len(augmented_images[split]),
            "original_boxes": {str(class_id): original_box_counts[class_id] for class_id in sorted(VALID_CLASS_IDS)},
            "augmented_boxes": {str(class_id): augmented_box_counts[class_id] for class_id in sorted(VALID_CLASS_IDS)},
        }

    if not original_images["train"].issubset(augmented_images["train"]):
        raise ValueError("train: augmented dataset is missing original images")

    extra_train_stems = {
        Path(name).stem for name in augmented_images["train"] - original_images["train"]
    }
    extra_pipe_count = validate_labels(
        [augmented_labels["train"][stem] for stem in sorted(extra_train_stems)]
    )[3]
    if extra_pipe_count == 0:
        raise ValueError("train: no class 3 Pipe bbox found in generated augmentation samples")
    report["train"]["generated_images"] = len(extra_train_stems)
    report["train"]["generated_pipe_boxes"] = extra_pipe_count

    for split in ("val", "test"):
        if original_images[split] != augmented_images[split]:
            raise ValueError(f"{split}: image set changed; val/test must not be augmented")
        original_image_files = image_files(original_dir, split)
        augmented_image_files = image_files(augmented_dir, split)
        for name, original_path in original_image_files.items():
            if sha256(original_path) != sha256(augmented_image_files[name]):
                raise ValueError(f"{split}: image content changed for {name}")
        for stem, original_path in original_labels[split].items():
            if original_path.read_bytes() != augmented_labels[split][stem].read_bytes():
                raise ValueError(f"{split}: label changed for {stem}")

    report["three_vs_four_class_images"] = compare_generated_images(
        original_images["train"],
        three_class_augmented_dir,
        augmented_dir,
    )

    return report


def main() -> int:
    args = parse_args()
    try:
        report = validate_dataset(
            args.original_dir,
            args.augmented_dir,
            args.split_dir,
            args.three_class_augmented_dir,
        )
    except (OSError, ValueError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Validation passed: dataset structure, labels, splits, and generated image hashes are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
