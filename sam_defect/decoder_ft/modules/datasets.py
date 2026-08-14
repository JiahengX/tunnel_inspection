"""Dataset utilities for SAM decoder fine-tuning."""

from __future__ import annotations

import random
import warnings
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from segment_anything.utils.transforms import ResizeLongestSide

from sam_defect.scripts.eval_sam1 import (
    find_image_path,
    load_instances,
    point_prompt_from_mask,
    polygon_to_mask,
    read_split,
)
from sam_defect.decoder_ft.modules.prompts import mask_to_jittered_box


DEFECT_LABELS = ("Crack", "Spalling", "Water stain")
SIZE_BUCKETS = ("small", "medium", "large")


def polygon_area(points: list[list[float]]) -> float:
    area = 0.0
    for idx, point in enumerate(points):
        next_point = points[(idx + 1) % len(points)]
        area += float(point[0]) * float(next_point[1]) - float(next_point[0]) * float(point[1])
    return abs(area) * 0.5


def size_bucket_for_rank(rank: int, count: int) -> str:
    small_end = count // 3
    medium_end = (2 * count) // 3
    if rank < small_end:
        return "small"
    if rank < medium_end:
        return "medium"
    return "large"


def mask_to_padded_sam_target(mask: np.ndarray, image_size: int) -> torch.Tensor:
    """Resize and pad a binary mask to SAM's square image-encoder input space."""
    height, width = mask.shape
    scale = image_size / max(height, width)
    new_height = int(height * scale + 0.5)
    new_width = int(width * scale + 0.5)
    resized = cv2.resize(
        mask.astype(np.uint8),
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST,
    )
    padded = np.zeros((image_size, image_size), dtype=np.float32)
    padded[:new_height, :new_width] = resized
    return torch.as_tensor(padded[None, None, :, :], dtype=torch.float32)


class SamInstanceDataset(Dataset):
    """Labelme defect instances prepared as SAM promptable segmentation samples."""

    def __init__(
        self,
        data_dir: Path,
        split_file: Path,
        prompt_type: str,
        image_size: int,
        seed: int,
        enable_augmentation: bool = False,
        warmup_aug_epochs: int = 5,
        small_crop_prob: float = 0.6,
        small_crop_size_choices: tuple[int, ...] = (384, 512),
        flip_prob: float = 0.5,
        rotation_degree: float = 5.0,
        sample_weight_alpha: float = 0.5,
        max_sample_weight: float = 5.0,
        box_jitter: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.prompt_type = prompt_type
        self.transform = ResizeLongestSide(image_size)
        self.rng = random.Random(seed)
        self.enable_augmentation = enable_augmentation
        self.warmup_aug_epochs = warmup_aug_epochs
        self.small_crop_prob = small_crop_prob
        self.small_crop_size_choices = small_crop_size_choices
        self.flip_prob = flip_prob
        self.rotation_degree = rotation_degree
        self.sample_weight_alpha = sample_weight_alpha
        self.max_sample_weight = max_sample_weight
        self.box_jitter = box_jitter
        self.current_epoch = 0
        self.samples = self._collect_samples(split_file)
        self._assign_size_groups()

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = epoch

    def _collect_samples(self, split_file: Path) -> list[dict]:
        samples: list[dict] = []
        for basename in read_split(split_file):
            image_path = find_image_path(self.data_dir, basename)
            if image_path is None:
                warnings.warn(f"Missing image for split entry {basename}", stacklevel=2)
                continue

            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                warnings.warn(f"Failed to read image {image_path}", stacklevel=2)
                continue

            height, width = image_bgr.shape[:2]
            for instance in load_instances(self.data_dir, basename, image_path.name, width, height):
                mask = polygon_to_mask(instance.polygon_points, height, width)
                if int(mask.sum()) == 0:
                    warnings.warn(
                        f"Skip empty mask: {instance.json_name} instance {instance.instance_id}",
                        stacklevel=2,
                    )
                    continue
                samples.append(
                    {
                        "image_path": image_path,
                        "instance": instance,
                        "area": polygon_area(instance.polygon_points),
                    }
                )
        return samples

    def _assign_size_groups(self) -> None:
        by_class: dict[str, list[tuple[int, float, str]]] = {class_name: [] for class_name in DEFECT_LABELS}
        for index, sample in enumerate(self.samples):
            instance = sample["instance"]
            by_class[instance.class_name].append((index, float(sample["area"]), instance.json_name))

        for class_name, class_items in by_class.items():
            ordered_items = sorted(class_items, key=lambda item: (item[1], item[2]))
            count = len(ordered_items)
            for rank, (index, _, _) in enumerate(ordered_items):
                size_bucket = size_bucket_for_rank(rank, count)
                self.samples[index]["size_bucket"] = size_bucket
                self.samples[index]["group_name"] = f"{size_bucket}_{class_name}"

    def __len__(self) -> int:
        return len(self.samples)

    def class_counts(self) -> Counter[str]:
        """Return instance counts per class for this dataset."""
        return Counter(sample["instance"].class_name for sample in self.samples)

    def group_counts(self) -> Counter[str]:
        """Return instance counts per class-size subgroup for this dataset."""
        return Counter(str(sample["group_name"]) for sample in self.samples)

    def sample_weights(self) -> list[float]:
        """Return smoothed inverse-frequency 9-subgroup weights."""
        counts = self.group_counts()
        total_count = max(sum(counts.values()), 1)
        weights: list[float] = []
        for sample in self.samples:
            group_count = max(counts[str(sample["group_name"])], 1)
            weight = (total_count / group_count) ** self.sample_weight_alpha
            weights.append(min(weight, self.max_sample_weight))
        return weights

    def _should_augment(self) -> bool:
        return self.enable_augmentation and self.current_epoch > self.warmup_aug_epochs

    def _mask_bbox(self, mask: np.ndarray) -> tuple[int, int, int, int] | None:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    def _small_defect_crop(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        bbox = self._mask_bbox(mask)
        if bbox is None:
            return image, mask

        height, width = mask.shape
        crop_size = min(self.rng.choice(self.small_crop_size_choices), height, width)
        x_min, y_min, x_max, y_max = bbox
        center_x = (x_min + x_max) * 0.5
        center_y = (y_min + y_max) * 0.5
        jitter = crop_size * 0.2
        center_x += self.rng.uniform(-jitter, jitter)
        center_y += self.rng.uniform(-jitter, jitter)

        left = int(round(center_x - crop_size * 0.5))
        top = int(round(center_y - crop_size * 0.5))
        left = max(0, min(left, width - crop_size))
        top = max(0, min(top, height - crop_size))
        right = left + crop_size
        bottom = top + crop_size
        return image[top:bottom, left:right], mask[top:bottom, left:right]

    def _random_scale(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        size_bucket: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        scale = self.rng.uniform(1.0, 1.25) if size_bucket == "small" else self.rng.uniform(0.9, 1.1)
        if abs(scale - 1.0) < 1e-3:
            return image, mask

        height, width = mask.shape
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        scaled_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        scaled_mask = cv2.resize(mask.astype(np.uint8), (new_width, new_height), interpolation=cv2.INTER_NEAREST)
        return scaled_image, scaled_mask.astype(bool)

    def _horizontal_flip(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.ascontiguousarray(image[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])

    def _light_rotation(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        angle = self.rng.uniform(-self.rotation_degree, self.rotation_degree)
        if abs(angle) < 1e-3:
            return image, mask

        height, width = mask.shape
        center = (width * 0.5, height * 0.5)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_image = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        rotated_mask = cv2.warpAffine(
            mask.astype(np.uint8),
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return rotated_image, rotated_mask.astype(bool)

    def _augment(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        size_bucket: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if size_bucket == "small" and self.rng.random() < self.small_crop_prob:
            image, mask = self._small_defect_crop(image, mask)

        image, mask = self._random_scale(image, mask, size_bucket)
        if self.rng.random() < self.flip_prob:
            image, mask = self._horizontal_flip(image, mask)
        image, mask = self._light_rotation(image, mask)
        return image, mask

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image_bgr = cv2.imread(str(sample["image_path"]), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to read image {sample['image_path']}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]
        instance = sample["instance"]
        mask = polygon_to_mask(instance.polygon_points, height, width)
        if int(mask.sum()) == 0:
            raise ValueError(f"Empty mask for {instance.json_name} instance {instance.instance_id}")

        size_bucket = str(sample["size_bucket"])
        if self._should_augment():
            image_rgb, mask = self._augment(image_rgb, mask, size_bucket)
            height, width = image_rgb.shape[:2]
            if int(mask.sum()) == 0:
                return self.__getitem__((index + 1) % len(self.samples))

        transformed_image = self.transform.apply_image(image_rgb)
        image_tensor = torch.as_tensor(transformed_image, dtype=torch.float32).permute(2, 0, 1)
        target = mask_to_padded_sam_target(mask, self.transform.target_length)

        item = {
            "image": image_tensor.unsqueeze(0),
            "target": target,
            "original_size": (height, width),
            "class_name": instance.class_name,
            "size_bucket": size_bucket,
            "group_name": sample["group_name"],
        }

        if self.prompt_type == "point":
            point_coords, point_labels = point_prompt_from_mask(mask)
            point_coords = self.transform.apply_coords(point_coords, (height, width))
            item["point_coords"] = torch.as_tensor(point_coords[None, :, :], dtype=torch.float32)
            item["point_labels"] = torch.as_tensor(point_labels[None, :], dtype=torch.int64)
        else:
            if self.box_jitter:
                box = mask_to_jittered_box(mask, self.rng)
            else:
                bbox = self._mask_bbox(mask)
                if bbox is None:
                    return self.__getitem__((index + 1) % len(self.samples))
                box = np.asarray(bbox, dtype=np.float32)
            box = self.transform.apply_boxes(box[None, :], (height, width))
            item["box"] = torch.as_tensor(box, dtype=torch.float32)

        return item


def collate_samples(batch: list[dict]) -> list[dict]:
    """Keep variable-size SAM samples as a list for gradient accumulation per batch."""
    return batch
