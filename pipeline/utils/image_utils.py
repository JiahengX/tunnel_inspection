"""Image I/O helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def iter_images(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(item for item in path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES)


def images_from_split(image_dir: str | Path, split_file: str | Path) -> list[Path]:
    image_dir = Path(image_dir)
    split_file = Path(split_file)
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {image_dir}")
    if not split_file.is_file():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    image_paths = iter_images(image_dir)
    by_stem: dict[str, Path] = {}
    for image_path in image_paths:
        if image_path.stem in by_stem:
            raise ValueError(f"Duplicate image basename in {image_dir}: {image_path.stem}")
        by_stem[image_path.stem] = image_path

    names = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected: list[Path] = []
    missing: list[str] = []
    for name in names:
        relative_path = Path(name)
        direct_path = image_dir / relative_path
        if direct_path.is_file() and direct_path.suffix.lower() in IMAGE_SUFFIXES:
            selected.append(direct_path)
            continue

        image_path = by_stem.get(relative_path.stem)
        if image_path is None:
            missing.append(name)
        else:
            selected.append(image_path)

    if missing:
        preview = ", ".join(missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"{len(missing)} split images were not found in {image_dir}: {preview}{suffix}"
        )
    return selected


def read_rgb(path: str | Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
