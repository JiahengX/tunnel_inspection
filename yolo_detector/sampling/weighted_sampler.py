"""Weighted image sampler patch for Ultralytics YOLO training."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import WeightedRandomSampler


SIZE_BUCKETS = ("small", "medium", "large")
DEFAULT_CLASS_NAMES = ("Crack", "Spalling", "Water stain")
_PATCH_STATE: dict[str, object] = {}


@dataclass(frozen=True)
class SamplerStats:
    image_files: list[str | Path]
    image_groups: dict[Path, list[str]]
    subgroup_counts: Counter[str]
    subgroup_weights: dict[str, float]
    weights: torch.DoubleTensor
    thresholds: dict[int, tuple[float, float]]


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


def size_bucket_for_area(area: float, thresholds: tuple[float, float]) -> str:
    small_max, medium_max = thresholds
    if area <= small_max:
        return "small"
    if area <= medium_max:
        return "medium"
    return "large"


def collect_class_areas(image_files: Iterable[str | Path]) -> dict[int, list[float]]:
    areas: dict[int, list[float]] = {}
    for image_file in image_files:
        for class_id, area in read_yolo_boxes(label_path_from_image(image_file)):
            if area > 0:
                areas.setdefault(class_id, []).append(area)
    return areas


def area_thresholds_from_reference(reference_image_files: Iterable[str | Path]) -> dict[int, tuple[float, float]]:
    """Build fixed per-class small/medium thresholds from a reference dataset."""
    thresholds: dict[int, tuple[float, float]] = {}
    for class_id, areas in collect_class_areas(reference_image_files).items():
        sorted_areas = sorted(areas)
        if not sorted_areas:
            continue
        small_idx = max(min(len(sorted_areas) // 3, len(sorted_areas) - 1), 0)
        medium_idx = max(min((2 * len(sorted_areas)) // 3, len(sorted_areas) - 1), 0)
        thresholds[class_id] = (sorted_areas[small_idx], sorted_areas[medium_idx])
    return thresholds


def assign_subgroups(image_files: Iterable[str | Path], thresholds: dict[int, tuple[float, float]]) -> dict[Path, list[str]]:
    image_groups: dict[Path, list[str]] = {}
    for image_file in image_files:
        label_path = label_path_from_image(image_file)
        groups: list[str] = []
        for class_id, area in read_yolo_boxes(label_path):
            if class_id not in thresholds or area <= 0:
                continue
            groups.append(f"{size_bucket_for_area(area, thresholds[class_id])}_{class_id}")
        image_groups[label_path] = groups
    return image_groups


def compute_sampler_stats(image_files: list[str | Path], thresholds: dict[int, tuple[float, float]]) -> SamplerStats:
    image_groups = assign_subgroups(image_files, thresholds)
    subgroup_counts = Counter(group for groups in image_groups.values() for group in groups)
    subgroup_weights = {group: 1.0 / math.sqrt(count) for group, count in subgroup_counts.items() if count > 0}
    default_weight = min(subgroup_weights.values(), default=1.0)

    weights = []
    for image_file in image_files:
        groups = image_groups.get(label_path_from_image(image_file), [])
        weights.append(max((subgroup_weights[group] for group in groups), default=default_weight))
    return SamplerStats(image_files, image_groups, subgroup_counts, subgroup_weights, torch.as_tensor(weights, dtype=torch.double), thresholds)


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


def reference_image_files(reference_dataset_dir: Path | None, fallback_image_files: list[str | Path]) -> list[Path]:
    if reference_dataset_dir is not None:
        files: list[Path] = []
        for split in ("train", "val", "test"):
            image_dir = reference_dataset_dir / "images" / split
            if image_dir.exists():
                files.extend(path for path in sorted(image_dir.iterdir()) if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
        if files:
            return files
    print("WeightedSampler warning: reference dataset not found; using current training images to build size thresholds.")
    return [Path(path) for path in fallback_image_files]


def format_group(group: str, class_names: tuple[str, ...]) -> str:
    size, class_id = group.rsplit("_", 1)
    class_idx = int(class_id)
    class_name = class_names[class_idx] if 0 <= class_idx < len(class_names) else class_id
    return f"{size}_{class_name}"


def log_sampler_stats(stats: SamplerStats, class_names: tuple[str, ...]) -> None:
    if not stats.weights.numel():
        print("WeightedSampler: empty train image list.")
        return

    print("WeightedSampler enabled")
    print("WeightedSampler sampler type: torch.utils.data.WeightedRandomSampler")
    print(f"WeightedSampler num_samples: {len(stats.image_files)}, replacement: True, shuffle: False")
    print(f"WeightedSampler image weight range: {stats.weights.min().item():.6f} - {stats.weights.max().item():.6f}")
    print("WeightedSampler fixed area thresholds:")
    for class_id in sorted(stats.thresholds):
        class_name = class_names[class_id] if 0 <= class_id < len(class_names) else str(class_id)
        small_max, medium_max = stats.thresholds[class_id]
        print(f"  {class_name}: small<= {small_max:.8f}, medium<= {medium_max:.8f}")
    print("WeightedSampler subgroup counts:")
    for group in sorted(stats.subgroup_counts):
        print(f"  {format_group(group, class_names)}: count={stats.subgroup_counts[group]}, weight={stats.subgroup_weights[group]:.6f}")

    preview = list(zip(stats.image_files[:8], stats.weights[:8].tolist()))
    print("WeightedSampler image weight preview:")
    for image_file, weight in preview:
        groups = [format_group(group, class_names) for group in stats.image_groups.get(label_path_from_image(image_file), [])]
        print(f"  {Path(image_file).name}: weight={weight:.6f}, groups={groups or ['none']}")

    sampled_indices = torch.multinomial(stats.weights, num_samples=len(stats.weights), replacement=True)
    sampled_groups: Counter[str] = Counter()
    for idx in sampled_indices.tolist():
        sampled_groups.update(stats.image_groups.get(label_path_from_image(stats.image_files[idx]), []))
    if sampled_groups:
        print("WeightedSampler one-epoch sampled subgroup frequency estimate:")
        for group in sorted(sampled_groups):
            print(f"  {format_group(group, class_names)}: {sampled_groups[group]}")


def build_weighted_dataloader(original_build_dataloader):
    """Wrap Ultralytics build_dataloader and replace train shuffle with WeightedRandomSampler."""

    def wrapped(dataset, batch, workers, shuffle=True, rank=-1, *args, **kwargs):
        if not shuffle:
            return original_build_dataloader(dataset, batch, workers, shuffle=shuffle, rank=rank, *args, **kwargs)
        if rank not in (-1, 0):
            raise RuntimeError("WeightedSampler currently supports single-process training only; DDP ranks need a custom distributed sampler.")

        try:
            import ultralytics.data.build as build

            image_files = dataset_image_files(dataset)
            reference_files = reference_image_files(_PATCH_STATE.get("reference_dataset_dir"), image_files)  # type: ignore[arg-type]
            thresholds = area_thresholds_from_reference(reference_files)
            stats = compute_sampler_stats(image_files, thresholds)
            sampler = WeightedRandomSampler(stats.weights, num_samples=len(image_files), replacement=True)
            if not _PATCH_STATE.get("logged", False):
                if any("augmented" in Path(path).parts for path in image_files):
                    print("WeightedSampler note: augmented training data detected; subgroup counts and image weights are computed on augmented data.")
                log_sampler_stats(stats, _PATCH_STATE.get("class_names", DEFAULT_CLASS_NAMES))  # type: ignore[arg-type]
                _PATCH_STATE["logged"] = True
            generator = torch.Generator()
            generator.manual_seed(6148914691236517205 + max(rank, 0))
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


def install_weighted_sampler_patch(reference_dataset_dir: str | Path | None = None, class_names: tuple[str, ...] = DEFAULT_CLASS_NAMES) -> None:
    """Patch common Ultralytics build_dataloader references used by detection training."""
    import inspect

    import ultralytics.data.build as build

    _PATCH_STATE["reference_dataset_dir"] = Path(reference_dataset_dir) if reference_dataset_dir else None
    _PATCH_STATE["class_names"] = class_names
    _PATCH_STATE["logged"] = False

    if getattr(build.build_dataloader, "_weighted_sampler_patch", False):
        return

    original = build.build_dataloader
    print(f"WeightedSampler reference dataset: {_PATCH_STATE['reference_dataset_dir']}")
    print(f"WeightedSampler patch target: ultralytics.data.build.build_dataloader{inspect.signature(original)}")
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
