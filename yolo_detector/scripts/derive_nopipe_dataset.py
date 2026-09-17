#!/usr/bin/env python3
"""Derive a three-class YOLO dataset by removing Pipe annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
SOURCE_CLASS_IDS = {0, 1, 2, 3}
DERIVED_CLASS_IDS = {0, 1, 2}
PIPE_CLASS_ID = 3
CLASS_NAMES = ("Crack", "Spalling", "Water stain")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=Path("data/derived/yolo/augmented_4"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/derived/yolo/augmented_4_nopipe"))
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Validate an existing derived dataset without modifying it.",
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


def label_files(dataset_dir: Path, split: str) -> dict[str, Path]:
    label_dir = dataset_dir / "labels" / split
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Missing label directory: {label_dir}")
    return {path.stem: path for path in label_dir.glob("*.txt")}


def parse_label_line(
    raw_line: bytes,
    path: Path,
    line_number: int,
    allowed_class_ids: set[int],
) -> int | None:
    stripped = raw_line.strip()
    if not stripped:
        return None
    parts = stripped.split()
    if len(parts) != 5:
        raise ValueError(f"{path}:{line_number}: expected 5 YOLO fields, got {len(parts)}")
    try:
        class_id = int(parts[0])
        cx, cy, width, height = map(float, parts[1:])
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: invalid numeric value") from exc
    if class_id not in allowed_class_ids:
        raise ValueError(f"{path}:{line_number}: unexpected class id {class_id}")
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < width <= 1.0 and 0.0 < height <= 1.0):
        raise ValueError(f"{path}:{line_number}: invalid normalized bbox")
    if cx - width / 2 < -1e-6 or cy - height / 2 < -1e-6:
        raise ValueError(f"{path}:{line_number}: bbox starts outside image")
    if cx + width / 2 > 1.0 + 1e-6 or cy + height / 2 > 1.0 + 1e-6:
        raise ValueError(f"{path}:{line_number}: bbox ends outside image")
    return class_id


def filtered_label_bytes(path: Path) -> bytes:
    output = bytearray()
    for line_number, raw_line in enumerate(path.read_bytes().splitlines(keepends=True), start=1):
        class_id = parse_label_line(raw_line, path, line_number, SOURCE_CLASS_IDS)
        if class_id != PIPE_CLASS_ID:
            output.extend(raw_line)
    return bytes(output)


def count_boxes(path: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    for line_number, raw_line in enumerate(path.read_bytes().splitlines(keepends=True), start=1):
        class_id = parse_label_line(raw_line, path, line_number, DERIVED_CLASS_IDS)
        if class_id is not None:
            counts[class_id] += 1
    return counts


def data_yaml_content(output_dir: Path) -> str:
    names = "\n".join(f"  {class_id}: {name}" for class_id, name in enumerate(CLASS_NAMES))
    return (
        f"path: {output_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        f"names:\n{names}\n"
    )


def derive_dataset(source_dir: Path, output_dir: Path) -> None:
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("source_dir and output_dir must be different")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    filtered_labels: dict[str, dict[str, bytes]] = {}
    source_images: dict[str, dict[str, Path]] = {}
    for split in SPLITS:
        source_images[split] = image_files(source_dir, split)
        labels = label_files(source_dir, split)
        image_stems = {Path(name).stem for name in source_images[split]}
        if set(labels) != image_stems:
            raise ValueError(f"{split}: source image/label stems do not match")
        filtered_labels[split] = {
            stem: filtered_label_bytes(path)
            for stem, path in labels.items()
        }

    for split in SPLITS:
        image_output = output_dir / "images" / split
        label_output = output_dir / "labels" / split
        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)
        for name, source_path in source_images[split].items():
            destination = image_output / name
            relative_source = os.path.relpath(source_path.absolute(), start=destination.parent.absolute())
            destination.symlink_to(relative_source)
        for stem, content in filtered_labels[split].items():
            (label_output / f"{stem}.txt").write_bytes(content)

    (output_dir / "data.yaml").write_text(data_yaml_content(output_dir), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(source_dir: Path, output_dir: Path) -> dict[str, dict]:
    report: dict[str, dict] = {}
    total_hashes = 0

    expected_yaml = data_yaml_content(output_dir)
    data_yaml = output_dir / "data.yaml"
    if not data_yaml.is_file() or data_yaml.read_text(encoding="utf-8") != expected_yaml:
        raise ValueError(f"Unexpected three-class data.yaml: {data_yaml}")

    for split in SPLITS:
        source_images = image_files(source_dir, split)
        derived_images = image_files(output_dir, split)
        if set(source_images) != set(derived_images):
            raise ValueError(f"{split}: source and derived image sets differ")
        for name, source_path in source_images.items():
            if not derived_images[name].is_symlink() or not derived_images[name].samefile(source_path):
                raise ValueError(f"{split}: image is not a symlink to the source image: {name}")
            if sha256(source_path) != sha256(derived_images[name]):
                raise ValueError(f"{split}: image SHA-256 differs for {name}")
            total_hashes += 1

        source_labels = label_files(source_dir, split)
        derived_labels = label_files(output_dir, split)
        expected_stems = {Path(name).stem for name in source_images}
        if set(source_labels) != expected_stems or set(derived_labels) != expected_stems:
            raise ValueError(f"{split}: image/label stems do not match")

        counts: Counter[int] = Counter()
        for stem, source_path in source_labels.items():
            expected = filtered_label_bytes(source_path)
            actual = derived_labels[stem].read_bytes()
            if actual != expected:
                raise ValueError(f"{split}: non-Pipe label content differs for {stem}")
            counts.update(count_boxes(derived_labels[stem]))

        report[split] = {
            "images": len(derived_images),
            "bbox_counts": {str(class_id): counts[class_id] for class_id in sorted(DERIVED_CLASS_IDS)},
        }

    report["image_sha256"] = {"verified_files": total_hashes}
    return report


def main() -> int:
    args = parse_args()
    try:
        if not args.validate_only:
            derive_dataset(args.source_dir, args.output_dir)
        report = validate_dataset(args.source_dir, args.output_dir)
    except (OSError, ValueError) as exc:
        print(f"Derivation/validation failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Derivation/validation passed: images are identical and all Pipe labels were removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
