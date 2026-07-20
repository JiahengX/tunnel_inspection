"""Build an augmented YOLO dataset while keeping val/test unchanged."""

from __future__ import annotations

import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from yolo_detector.augmentation.crop_augmentation import augment_crop
from yolo_detector.augmentation.instance_crop import Box, collect_instances, crop_instance, find_images, write_boxes
from yolo_detector.augmentation.minority_mosaic import make_mosaic


CLASS_NAMES = ("Crack", "Spalling", "Water stain")
TARGET_CLASS_IDS = (0, 1)
SPLITS = ("train", "val", "test")


def link_or_copy(src: Path, dst: Path, copy_images: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_images:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def copy_original_dataset(input_dir: Path, output_dir: Path, copy_images: bool) -> None:
    """Copy or link the original dataset before appending augmented train samples."""
    for split in SPLITS:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image_path in find_images(input_dir / "images" / split):
            link_or_copy(image_path, output_dir / "images" / split / image_path.name, copy_images)
        for label_path in sorted((input_dir / "labels" / split).glob("*.txt")):
            shutil.copy2(label_path, output_dir / "labels" / split / label_path.name)


def write_data_yaml(output_dir: Path) -> None:
    names = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES))
    (output_dir / "data.yaml").write_text(
        f"path: {output_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n{names}\n",
        encoding="utf-8",
    )


def build_augmented_dataset(
    input_dir: Path,
    output_dir: Path,
    crack_target: int = 900,
    spalling_target: int = 700,
    crop_context: float = 1.2,
    min_crop_size: int = 128,
    rotation: float = 10.0,
    scale_min: float = 0.9,
    scale_max: float = 1.1,
    min_visible_ratio: float = 0.2,
    mosaic_count: int = 0,
    copy_images: bool = False,
    seed: int = 42,
) -> None:
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("output_dir must be different from input_dir.")

    random.seed(seed)
    np.random.seed(seed)
    copy_original_dataset(input_dir, output_dir, copy_images)

    instances = collect_instances(input_dir, "train", TARGET_CLASS_IDS)
    targets = {0: crack_target, 1: spalling_target}
    counts = Counter((instance.box.class_id, instance.bucket) for instance in instances)
    by_group: dict[tuple[int, str], list] = {}
    for instance in instances:
        by_group.setdefault((instance.box.class_id, instance.bucket), []).append(instance)

    image_out = output_dir / "images" / "train"
    label_out = output_dir / "labels" / "train"
    generated_crops: list[tuple[np.ndarray, list[Box]]] = []
    index = 0
    for group, group_instances in by_group.items():
        class_id, bucket = group
        for _ in range(max(targets[class_id] - counts[group], 0)):
            instance = random.choice(group_instances)
            image = cv2.imread(str(instance.image_path))
            if image is None:
                continue
            crop, boxes = crop_instance(image, instance.boxes, instance.box, crop_context, min_crop_size, min_visible_ratio)
            crop, boxes = augment_crop(crop, boxes, rotation, scale_min, scale_max)
            if not boxes:
                continue
            name = f"aug_{CLASS_NAMES[class_id].lower().replace(' ', '_')}_{bucket}_{index:06d}"
            cv2.imwrite(str(image_out / f"{name}.jpg"), crop)
            write_boxes(label_out / f"{name}.txt", boxes, crop.shape[1], crop.shape[0])
            generated_crops.append((crop, boxes))
            index += 1

    for mosaic_idx in range(mosaic_count):
        if len(generated_crops) < 4:
            break
        mosaic, boxes = make_mosaic(random.sample(generated_crops, 4))
        name = f"mosaic_minority_{mosaic_idx:06d}"
        cv2.imwrite(str(image_out / f"{name}.jpg"), mosaic)
        write_boxes(label_out / f"{name}.txt", boxes, mosaic.shape[1], mosaic.shape[0])

    write_data_yaml(output_dir)
