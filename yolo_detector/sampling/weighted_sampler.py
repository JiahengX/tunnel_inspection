"""Weighted image sampler patch for Ultralytics YOLO training."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import WeightedRandomSampler


SIZE_BUCKETS = ("small", "medium", "large")


def label_path_from_image(image_path: str | Path) -> Path:
    path = Path(image_path)
    parts = list(path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return path.with_suffix(".txt")


def read_yolo_boxes(label_path: Path) -> list[tuple[int, float]]:
    boxes: list[tuple[int, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        width = float(parts[3])
        height = float(parts[4])
        boxes.append((class_id, max(width * height, 0.0)))
    return boxes


def size_bucket_for_rank(rank: int, count: int) -> str:
    if rank < count // 3:
        return "small"
    if rank < (2 * count) // 3:
        return "medium"
    return "large"


def assign_subgroups(image_files: Iterable[str | Path]) -> dict[Path, list[str]]:
    per_class: dict[int, list[tuple[Path, float]]] = {}
    for image_file in image_files:
        label_path = label_path_from_image(image_file)
        for class_id, area in read_yolo_boxes(label_path):
            per_class.setdefault(class_id, []).append((label_path, area))

    label_groups: dict[Path, list[str]] = {}
    for class_id, records in per_class.items():
        records = sorted(records, key=lambda item: (item[1], item[0].name))
        count = len(records)
        for rank, (label_path, _) in enumerate(records):
            label_groups.setdefault(label_path, []).append(f"{size_bucket_for_rank(rank, count)}_{class_id}")
    return label_groups


def image_weights(image_files: list[str | Path]) -> torch.DoubleTensor:
    label_groups = assign_subgroups(image_files)
    group_counts = Counter(group for groups in label_groups.values() for group in groups)
    group_weights = {group: 1.0 / math.sqrt(count) for group, count in group_counts.items() if count > 0}
    default_weight = min(group_weights.values(), default=1.0)

    weights = []
    for image_file in image_files:
        groups = label_groups.get(label_path_from_image(image_file), [])
        weights.append(max((group_weights[group] for group in groups), default=default_weight))
    return torch.as_tensor(weights, dtype=torch.double)


def dataset_image_files(dataset) -> list[str]:
    for attr in ("im_files", "img_files", "image_files"):
        files = getattr(dataset, attr, None)
        if files:
            return list(files)
    labels = getattr(dataset, "labels", None)
    if labels:
        files = [item.get("im_file") for item in labels if item.get("im_file")]
        if files:
            return files
    raise AttributeError("Cannot find image file list on Ultralytics dataset.")


def build_weighted_dataloader(original_build_dataloader):
    """Wrap Ultralytics build_dataloader and replace train shuffle with WeightedRandomSampler."""

    def wrapped(dataset, batch, workers, shuffle=True, rank=-1, *args, **kwargs):
        if not shuffle or rank not in (-1, 0):
            return original_build_dataloader(dataset, batch, workers, shuffle=shuffle, rank=rank, *args, **kwargs)

        try:
            import ultralytics.data.build as build

            image_files = dataset_image_files(dataset)
            sampler = WeightedRandomSampler(image_weights(image_files), num_samples=len(image_files), replacement=True)
            generator = torch.Generator()
            generator.manual_seed(6148914691236517205 + rank)
            return build.InfiniteDataLoader(
                dataset=dataset,
                batch_size=batch,
                shuffle=False,
                sampler=sampler,
                num_workers=workers,
                pin_memory=True,
                collate_fn=getattr(dataset, "collate_fn", None),
                worker_init_fn=getattr(build, "seed_worker", None),
                generator=generator,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to build YOLO weighted sampler dataloader: {exc}") from exc

    return wrapped


def install_weighted_sampler_patch() -> None:
    """Patch common Ultralytics build_dataloader references used by detection training."""
    import ultralytics.data.build as build

    if getattr(build.build_dataloader, "_weighted_sampler_patch", False):
        return

    original = build.build_dataloader
    patched = build_weighted_dataloader(original)
    patched._weighted_sampler_patch = True  # type: ignore[attr-defined]
    build.build_dataloader = patched

    for module_name in ("ultralytics.models.yolo.detect.train", "ultralytics.models.yolo.train"):
        try:
            module = __import__(module_name, fromlist=["build_dataloader"])
        except Exception:
            continue
        if getattr(module, "build_dataloader", None) is original:
            module.build_dataloader = patched
