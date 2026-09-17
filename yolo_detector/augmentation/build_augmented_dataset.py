"""Build an augmented YOLO dataset while keeping val/test unchanged."""

from __future__ import annotations

import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from yolo_detector.augmentation.crop_augmentation import augment_crop
from yolo_detector.augmentation.instance_crop import (
    Box,
    collect_instances,
    crop_instance,
    find_images,
    is_crop_acceptable,
    write_boxes,
)
from yolo_detector.augmentation.minority_mosaic import make_mosaic


CLASS_NAMES = ("Crack", "Spalling", "Water stain")
PIPE_CLASS_ID = 3
PIPE_CLASS_NAME = "Pipe"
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


def write_data_yaml(output_dir: Path, class_names: tuple[str, ...] = CLASS_NAMES) -> None:
    names = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(class_names))
    (output_dir / "data.yaml").write_text(
        f"path: {output_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n{names}\n",
        encoding="utf-8",
    )


def build_augmented_dataset(
    input_dir: Path,
    output_dir: Path,
    crack_target: int = 900,
    spalling_target: int = 700,
    crop_scale: float = 2.0,
    min_crop_size: int = 256,
    rotation: float = 10.0,
    scale_min: float = 0.9,
    scale_max: float = 1.1,
    min_visible_ratio: float = 0.5,
    focus_min_visible_ratio: float = 0.9,
    center_jitter_ratio: float = 0.15,
    max_distractor_area_ratio: float = 0.35,
    max_water_stain_area_ratio: float = 0.25,
    max_distractor_to_focus_ratio: float = 8.0,
    contrast_aug_prob: float = 0.5,
    clahe_prob: float = 0.3,
    gamma_min: float = 0.8,
    gamma_max: float = 1.2,
    contrast_alpha_min: float = 0.9,
    contrast_alpha_max: float = 1.35,
    brightness_beta: float = 12.0,
    mosaic_count: int = 0,
    copy_images: bool = False,
    seed: int = 42,
    include_pipe: bool = False,
) -> None:
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("output_dir must be different from input_dir.")

    random.seed(seed)
    np.random.seed(seed)
    copy_original_dataset(input_dir, output_dir, copy_images)

    # Sampling remains strictly limited to Crack and Spalling. Pipe boxes are
    # carried with selected images but never become focus/target instances.
    instances = collect_instances(input_dir, "train", TARGET_CLASS_IDS)
    ignored_decision_class_ids = (PIPE_CLASS_ID,) if include_pipe else ()
    targets = {0: crack_target, 1: spalling_target}
    counts = Counter(instance.box.class_id for instance in instances)
    by_class: dict[int, list] = {}
    for instance in instances:
        by_class.setdefault(instance.box.class_id, []).append(instance)

    image_out = output_dir / "images" / "train"
    label_out = output_dir / "labels" / "train"
    generated_crops: list[tuple[np.ndarray, list[Box]]] = []
    index = 0
    success = 0
    skipped = 0
    failed = 0
    for class_id, class_instances in by_class.items():
        needed = max(targets[class_id] - counts[class_id], 0)
        for _ in range(needed):
            crop_result = None
            for _attempt in range(20):
                instance = random.choice(class_instances)
                image = cv2.imread(str(instance.image_path))
                if image is None:
                    skipped += 1
                    continue
                crop_result = crop_instance(
                    image,
                    instance.boxes,
                    instance.box,
                    crop_scale,
                    min_crop_size,
                    min_visible_ratio,
                    focus_min_visible_ratio,
                    center_jitter_ratio,
                    max_distractor_area_ratio,
                    max_water_stain_area_ratio,
                    max_distractor_to_focus_ratio,
                    ignored_distractor_class_ids=ignored_decision_class_ids,
                )
                if crop_result is not None:
                    break
            if crop_result is None:
                failed += 1
                continue

            crop, boxes = crop_result
            crop, boxes = augment_crop(
                crop,
                boxes,
                rotation,
                scale_min,
                scale_max,
                contrast_aug_prob,
                clahe_prob,
                gamma_min,
                gamma_max,
                contrast_alpha_min,
                contrast_alpha_max,
                brightness_beta,
            )
            if not boxes or boxes[0].class_id != class_id:
                failed += 1
                continue
            if not is_crop_acceptable(
                boxes,
                crop.shape[1],
                crop.shape[0],
                max_distractor_area_ratio,
                max_water_stain_area_ratio,
                max_distractor_to_focus_ratio,
                ignored_class_ids=ignored_decision_class_ids,
            ):
                failed += 1
                continue
            name = f"aug_{CLASS_NAMES[class_id].lower().replace(' ', '_')}_{index:06d}"
            cv2.imwrite(str(image_out / f"{name}.jpg"), crop)
            write_boxes(label_out / f"{name}.txt", boxes, crop.shape[1], crop.shape[0])
            generated_crops.append((crop, boxes))
            success += 1
            index += 1

    for mosaic_idx in range(mosaic_count):
        if len(generated_crops) < 4:
            break
        mosaic, boxes = make_mosaic(random.sample(generated_crops, 4))
        name = f"mosaic_minority_{mosaic_idx:06d}"
        cv2.imwrite(str(image_out / f"{name}.jpg"), mosaic)
        write_boxes(label_out / f"{name}.txt", boxes, mosaic.shape[1], mosaic.shape[0])

    class_names = CLASS_NAMES + ((PIPE_CLASS_NAME,) if include_pipe else ())
    write_data_yaml(output_dir, class_names)
    print(f"Original minority instances: Crack={counts[0]}, Spalling={counts[1]}")
    print(f"Augmented crops: success={success}, skipped={skipped}, failed={failed}")
