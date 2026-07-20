#!/usr/bin/env python3
"""Create a minority-class augmented YOLO dataset."""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CLASS_NAMES = ("Crack", "Spalling", "Water stain")
TARGET_CLASS_IDS = (0, 1)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Box:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(self.x2 - self.x1, 0.0) * max(self.y2 - self.y1, 0.0)


@dataclass(frozen=True)
class Instance:
    image_path: Path
    boxes: list[Box]
    box: Box
    bucket: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment Crack/Spalling YOLO training samples.")
    parser.add_argument("--input_dir", type=Path, default=Path("yolo_detector/datasets"))
    parser.add_argument("--output_dir", type=Path, default=Path("yolo_detector/datasets_aug"))
    parser.add_argument("--crack_target", type=int, default=900)
    parser.add_argument("--spalling_target", type=int, default=700)
    parser.add_argument("--crop_context", type=float, default=1.2)
    parser.add_argument("--min_crop_size", type=int, default=128)
    parser.add_argument("--rotation", type=float, default=10.0)
    parser.add_argument("--scale_min", type=float, default=0.9)
    parser.add_argument("--scale_max", type=float, default=1.1)
    parser.add_argument("--min_visible_ratio", type=float, default=0.2)
    parser.add_argument("--mosaic_count", type=int, default=0)
    parser.add_argument("--copy_images", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_boxes(label_path: Path, width: int, height: int) -> list[Box]:
    if not label_path.exists():
        return []
    boxes: list[Box] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        boxes.append(Box(class_id, x1, y1, x2, y2))
    return boxes


def write_boxes(label_path: Path, boxes: list[Box], width: int, height: int) -> None:
    lines = []
    for box in boxes:
        bw = max(box.x2 - box.x1, 0.0)
        bh = max(box.y2 - box.y1, 0.0)
        if bw < 1.0 or bh < 1.0:
            continue
        cx = (box.x1 + box.x2) / 2.0 / width
        cy = (box.y1 + box.y2) / 2.0 / height
        lines.append(f"{box.class_id} {cx:.8f} {cy:.8f} {bw / width:.8f} {bh / height:.8f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def find_images(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def link_or_copy(src: Path, dst: Path, copy_images: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_images:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def copy_original_dataset(input_dir: Path, output_dir: Path, copy_images: bool) -> None:
    # 保留原始 train/val/test，只在输出目录追加增强样本。
    for split in SPLITS:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image_path in find_images(input_dir / "images" / split):
            link_or_copy(image_path, output_dir / "images" / split / image_path.name, copy_images)
        for label_path in sorted((input_dir / "labels" / split).glob("*.txt")):
            shutil.copy2(label_path, output_dir / "labels" / split / label_path.name)


def assign_buckets(instances: list[tuple[Path, list[Box], Box]]) -> list[Instance]:
    # 与 splits_9 保持一致：每个类别内部按 bbox 面积三等分。
    grouped: list[Instance] = []
    for class_id in TARGET_CLASS_IDS:
        class_items = sorted(
            [item for item in instances if item[2].class_id == class_id],
            key=lambda item: (item[2].area, item[0].name),
        )
        count = len(class_items)
        for rank, item in enumerate(class_items):
            bucket = "small" if rank < count // 3 else "medium" if rank < (2 * count) // 3 else "large"
            grouped.append(Instance(*item, bucket=bucket))
    return grouped


def collect_train_instances(input_dir: Path) -> list[Instance]:
    items: list[tuple[Path, list[Box], Box]] = []
    for image_path in find_images(input_dir / "images" / "train"):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        boxes = read_boxes(input_dir / "labels" / "train" / f"{image_path.stem}.txt", width, height)
        for box in boxes:
            if box.class_id in TARGET_CLASS_IDS and box.area > 0:
                items.append((image_path, boxes, box))
    return assign_buckets(items)


def crop_instance(image: np.ndarray, boxes: list[Box], focus: Box, args: argparse.Namespace) -> tuple[np.ndarray, list[Box]]:
    # 以少数类实例为中心裁剪，同时保留裁剪区域内可见目标。
    height, width = image.shape[:2]
    box_w = focus.x2 - focus.x1
    box_h = focus.y2 - focus.y1
    crop_w = max(args.min_crop_size, int(box_w * (1.0 + args.crop_context)))
    crop_h = max(args.min_crop_size, int(box_h * (1.0 + args.crop_context)))
    cx = (focus.x1 + focus.x2) / 2.0
    cy = (focus.y1 + focus.y2) / 2.0
    x1 = int(np.clip(cx - crop_w / 2.0, 0, max(width - crop_w, 0)))
    y1 = int(np.clip(cy - crop_h / 2.0, 0, max(height - crop_h, 0)))
    x2 = min(x1 + crop_w, width)
    y2 = min(y1 + crop_h, height)

    crop = image[y1:y2, x1:x2].copy()
    crop_boxes: list[Box] = []
    for box in boxes:
        ix1, iy1 = max(box.x1, x1), max(box.y1, y1)
        ix2, iy2 = min(box.x2, x2), min(box.y2, y2)
        visible = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
        if visible <= 0 or visible / max(box.area, 1e-6) < args.min_visible_ratio:
            continue
        crop_boxes.append(Box(box.class_id, ix1 - x1, iy1 - y1, ix2 - x1, iy2 - y1))
    return crop, crop_boxes


def transform_boxes(boxes: list[Box], matrix: np.ndarray, width: int, height: int) -> list[Box]:
    transformed: list[Box] = []
    for box in boxes:
        corners = np.array([[box.x1, box.y1, 1], [box.x2, box.y1, 1], [box.x2, box.y2, 1], [box.x1, box.y2, 1]])
        points = corners @ matrix.T
        x1, y1 = points[:, 0].min(), points[:, 1].min()
        x2, y2 = points[:, 0].max(), points[:, 1].max()
        x1, y1 = np.clip([x1, y1], [0, 0], [width - 1, height - 1])
        x2, y2 = np.clip([x2, y2], [0, 0], [width - 1, height - 1])
        if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
            transformed.append(Box(box.class_id, float(x1), float(y1), float(x2), float(y2)))
    return transformed


def augment_crop(image: np.ndarray, boxes: list[Box], args: argparse.Namespace) -> tuple[np.ndarray, list[Box]]:
    # 对 crop 做轻量几何和颜色增强，bbox 使用同一个仿射矩阵同步变换。
    height, width = image.shape[:2]
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        boxes = [Box(box.class_id, width - box.x2, box.y1, width - box.x1, box.y2) for box in boxes]

    angle = random.uniform(-args.rotation, args.rotation)
    scale = random.uniform(args.scale_min, args.scale_max)
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
    image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    boxes = transform_boxes(boxes, matrix, width, height)

    alpha = random.uniform(0.85, 1.15)
    beta = random.uniform(-16, 16)
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return image, boxes


def make_mosaic(crops: list[tuple[np.ndarray, list[Box]]], size: int = 640) -> tuple[np.ndarray, list[Box]]:
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    boxes_out: list[Box] = []
    slots = ((0, 0), (size // 2, 0), (0, size // 2), (size // 2, size // 2))
    for (crop, boxes), (x0, y0) in zip(crops, slots):
        tile = size // 2
        h, w = crop.shape[:2]
        scale = min(tile / max(w, 1), tile / max(h, 1)) * random.uniform(0.8, 1.0)
        nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        px = x0 + random.randint(0, max(tile - nw, 0))
        py = y0 + random.randint(0, max(tile - nh, 0))
        canvas[py : py + nh, px : px + nw] = resized
        for box in boxes:
            boxes_out.append(Box(box.class_id, px + box.x1 * scale, py + box.y1 * scale, px + box.x2 * scale, py + box.y2 * scale))
    return canvas, boxes_out


def write_data_yaml(output_dir: Path) -> None:
    names = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES))
    content = f"path: {output_dir.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n{names}\n"
    (output_dir / "data.yaml").write_text(content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.input_dir.resolve() == args.output_dir.resolve():
        raise ValueError("output_dir must be different from input_dir to keep the original dataset unchanged.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    copy_original_dataset(args.input_dir, args.output_dir, args.copy_images)

    instances = collect_train_instances(args.input_dir)
    targets = {0: args.crack_target, 1: args.spalling_target}
    counts = Counter((instance.box.class_id, instance.bucket) for instance in instances)
    by_group: dict[tuple[int, str], list[Instance]] = {}
    for instance in instances:
        by_group.setdefault((instance.box.class_id, instance.bucket), []).append(instance)

    image_out = args.output_dir / "images" / "train"
    label_out = args.output_dir / "labels" / "train"
    generated_crops: list[tuple[np.ndarray, list[Box]]] = []
    index = 0
    for group, group_instances in by_group.items():
        class_id, bucket = group
        for _ in range(max(targets[class_id] - counts[group], 0)):
            instance = random.choice(group_instances)
            image = cv2.imread(str(instance.image_path))
            if image is None:
                continue
            crop, boxes = crop_instance(image, instance.boxes, instance.box, args)
            crop, boxes = augment_crop(crop, boxes, args)
            if not boxes:
                continue
            name = f"aug_{CLASS_NAMES[class_id].lower().replace(' ', '_')}_{bucket}_{index:06d}"
            cv2.imwrite(str(image_out / f"{name}.jpg"), crop)
            write_boxes(label_out / f"{name}.txt", boxes, crop.shape[1], crop.shape[0])
            generated_crops.append((crop, boxes))
            index += 1

    for mosaic_idx in range(args.mosaic_count):
        if len(generated_crops) < 4:
            break
        mosaic, boxes = make_mosaic(random.sample(generated_crops, 4))
        name = f"mosaic_minority_{mosaic_idx:06d}"
        cv2.imwrite(str(image_out / f"{name}.jpg"), mosaic)
        write_boxes(label_out / f"{name}.txt", boxes, mosaic.shape[1], mosaic.shape[0])

    write_data_yaml(args.output_dir)


if __name__ == "__main__":
    main()
