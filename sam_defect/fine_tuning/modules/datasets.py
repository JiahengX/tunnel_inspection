"""Dataset utilities for SAM decoder fine-tuning."""

from __future__ import annotations

import random
import warnings
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

from segment_anything.utils.transforms import ResizeLongestSide

from scripts.eval_sam1 import (
    find_image_path,
    load_instances,
    point_prompt_from_mask,
    polygon_to_mask,
    read_split,
)
from sam_defect.fine_tuning.modules.prompts import mask_to_jittered_box


class SamInstanceDataset(Dataset):
    """Labelme defect instances prepared as SAM promptable segmentation samples."""

    def __init__(
        self,
        data_dir: Path,
        split_file: Path,
        prompt_type: str,
        image_size: int,
        seed: int,
    ) -> None:
        self.data_dir = data_dir
        self.prompt_type = prompt_type
        self.transform = ResizeLongestSide(image_size)
        self.rng = random.Random(seed)
        self.samples = self._collect_samples(split_file)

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
                    }
                )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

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

        transformed_image = self.transform.apply_image(image_rgb)
        image_tensor = torch.as_tensor(transformed_image, dtype=torch.float32).permute(2, 0, 1)
        target = torch.as_tensor(mask[None, None, :, :], dtype=torch.float32)

        item = {
            "image": image_tensor.unsqueeze(0),
            "target": target,
            "original_size": (height, width),
            "class_name": instance.class_name,
        }

        if self.prompt_type == "point":
            point_coords, point_labels = point_prompt_from_mask(mask)
            point_coords = self.transform.apply_coords(point_coords, (height, width))
            item["point_coords"] = torch.as_tensor(point_coords[None, :, :], dtype=torch.float32)
            item["point_labels"] = torch.as_tensor(point_labels[None, :], dtype=torch.int64)
        else:
            box = mask_to_jittered_box(mask, self.rng)
            box = self.transform.apply_boxes(box[None, :], (height, width))
            item["box"] = torch.as_tensor(box, dtype=torch.float32)

        return item


def collate_samples(batch: list[dict]) -> list[dict]:
    """Keep variable-size SAM samples as a list for gradient accumulation per batch."""
    return batch

