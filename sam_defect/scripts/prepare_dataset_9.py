#!/usr/bin/env python3
"""Create image-level train/val/test splits stratified by defect class and size."""

from __future__ import annotations

import argparse
import csv
import json
import random
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


DEFECT_LABELS = ("Crack", "Spalling", "Water stain")
SIZE_BUCKETS = ("small", "medium", "large")
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class InstanceRecord:
    image_basename: str
    class_name: str
    area: float
    group_name: str = ""


@dataclass(frozen=True)
class ImageRecord:
    basename: str
    group_counts: dict[str, int]
    primary_group: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create 9-subgroup stratified dataset splits.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--output_split_dir", type=Path, default=Path("data/derived/sam/splits_9"))
    parser.add_argument("--output_stats_dir", type=Path, default=Path("outputs/dataset_stats_9"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    return parser.parse_args()


def load_json(json_path: Path) -> dict | None:
    try:
        with json_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        warnings.warn(f"Skip unreadable annotation {json_path}: {exc}", stacklevel=2)
        return None


def find_image_path(data_dir: Path, basename: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        image_path = data_dir / f"{basename}{suffix}"
        if image_path.exists():
            return image_path
    return None


def polygon_area(points: list[list[float]]) -> float:
    area = 0.0
    for idx, point in enumerate(points):
        next_point = points[(idx + 1) % len(points)]
        area += float(point[0]) * float(next_point[1]) - float(next_point[0]) * float(point[1])
    return abs(area) * 0.5


def collect_instances(data_dir: Path) -> list[InstanceRecord]:
    instances: list[InstanceRecord] = []
    for json_path in sorted(data_dir.glob("*.json")):
        basename = json_path.stem
        if find_image_path(data_dir, basename) is None:
            warnings.warn(f"Missing image for annotation {json_path}", stacklevel=2)
            continue

        annotation = load_json(json_path)
        if annotation is None:
            continue

        for shape in annotation.get("shapes", []):
            label = shape.get("label")
            points = shape.get("points") or []
            if label not in DEFECT_LABELS:
                continue
            if len(points) < 3:
                warnings.warn(f"Ignore invalid polygon in {json_path}: label={label}", stacklevel=2)
                continue
            area = polygon_area(points)
            if area <= 0:
                continue
            instances.append(InstanceRecord(basename, label, area))
    return instances


def size_bucket_for_rank(rank: int, count: int) -> str:
    small_end = count // 3
    medium_end = (2 * count) // 3
    if rank < small_end:
        return "small"
    if rank < medium_end:
        return "medium"
    return "large"


def assign_groups(instances: list[InstanceRecord]) -> list[InstanceRecord]:
    by_class: dict[str, list[InstanceRecord]] = {class_name: [] for class_name in DEFECT_LABELS}
    for instance in instances:
        by_class[instance.class_name].append(instance)

    grouped: list[InstanceRecord] = []
    for class_name in DEFECT_LABELS:
        class_instances = sorted(by_class[class_name], key=lambda item: (item.area, item.image_basename))
        count = len(class_instances)
        for rank, instance in enumerate(class_instances):
            size_bucket = size_bucket_for_rank(rank, count)
            group_name = f"{size_bucket}_{class_name}"
            grouped.append(
                InstanceRecord(
                    image_basename=instance.image_basename,
                    class_name=instance.class_name,
                    area=instance.area,
                    group_name=group_name,
                )
            )
    return grouped


def group_order() -> tuple[str, ...]:
    return tuple(f"{size}_{class_name}" for class_name in DEFECT_LABELS for size in SIZE_BUCKETS)


def select_primary_group(group_counts: Counter[str], global_counts: Counter[str]) -> str:
    for size in SIZE_BUCKETS:
        candidates = [group for group, count in group_counts.items() if count > 0 and group.startswith(f"{size}_")]
        if candidates:
            return min(candidates, key=lambda group: (global_counts[group], group))
    raise ValueError("Cannot select primary group for an empty image.")


def build_image_records(instances: list[InstanceRecord]) -> list[ImageRecord]:
    per_image: dict[str, Counter[str]] = {}
    global_counts: Counter[str] = Counter(instance.group_name for instance in instances)

    for instance in instances:
        per_image.setdefault(instance.image_basename, Counter())[instance.group_name] += 1

    records: list[ImageRecord] = []
    for basename, counts in per_image.items():
        records.append(
            ImageRecord(
                basename=basename,
                group_counts=dict(counts),
                primary_group=select_primary_group(counts, global_counts),
            )
        )
    return sorted(records, key=lambda record: record.basename)


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio < 0 for ratio in ratios):
        raise ValueError("Split ratios must be non-negative.")
    total = sum(ratios)
    if total <= 0:
        raise ValueError("At least one split ratio must be positive.")
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")


def target_split_sizes(n_items: int, ratios: dict[str, float]) -> dict[str, int]:
    train_size = int(round(n_items * ratios["train"]))
    val_size = int(round(n_items * ratios["val"]))
    train_size = min(train_size, n_items)
    val_size = min(val_size, n_items - train_size)
    return {
        "train": train_size,
        "val": val_size,
        "test": n_items - train_size - val_size,
    }


def record_priority(record: ImageRecord, group_totals: Counter[str], rng: random.Random) -> tuple[float, int, float]:
    rare_score = sum(count / max(group_totals[group], 1) for group, count in record.group_counts.items())
    return (-rare_score, -sum(record.group_counts.values()), rng.random())


def choose_split(
    record: ImageRecord,
    split_group_counts: dict[str, Counter[str]],
    split_items: dict[str, list[ImageRecord]],
    target_group_counts: dict[str, dict[str, float]],
    target_sizes: dict[str, int],
) -> str:
    candidates = [name for name in SPLIT_NAMES if len(split_items[name]) < target_sizes[name]]
    if not candidates:
        raise RuntimeError("No split has remaining capacity.")

    def score(split_name: str) -> tuple[float, float, int]:
        group_deficit = 0.0
        for group_name, count in record.group_counts.items():
            target = max(target_group_counts[split_name][group_name], 1e-6)
            current = split_group_counts[split_name][group_name]
            group_deficit += count * (target - current) / target
        size_deficit = target_sizes[split_name] - len(split_items[split_name])
        return (group_deficit, size_deficit, -SPLIT_NAMES.index(split_name))

    return max(candidates, key=score)


def greedy_group_stratified_split(
    records: list[ImageRecord],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[ImageRecord]]:
    rng = random.Random(seed)
    group_totals: Counter[str] = Counter()
    for record in records:
        group_totals.update(record.group_counts)

    ordered_records = sorted(records, key=lambda record: record_priority(record, group_totals, rng))
    target_sizes = target_split_sizes(len(records), ratios)
    groups = group_order()
    target_group_counts = {
        split_name: {
            group_name: group_totals[group_name] * ratios[split_name]
            for group_name in groups
        }
        for split_name in SPLIT_NAMES
    }

    split_items: dict[str, list[ImageRecord]] = {name: [] for name in SPLIT_NAMES}
    split_group_counts: dict[str, Counter[str]] = {name: Counter() for name in SPLIT_NAMES}

    for record in ordered_records:
        split_name = choose_split(record, split_group_counts, split_items, target_group_counts, target_sizes)
        split_items[split_name].append(record)
        split_group_counts[split_name].update(record.group_counts)

    for split_name in SPLIT_NAMES:
        split_items[split_name].sort(key=lambda record: record.basename)
    return split_items


def write_splits(splits: dict[str, list[ImageRecord]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in SPLIT_NAMES:
        split_path = output_dir / f"{split_name}.txt"
        with split_path.open("w", encoding="utf-8") as f:
            for record in splits[split_name]:
                f.write(f"{record.basename}\n")


def write_stats(splits: dict[str, list[ImageRecord]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = group_order()
    split_counts: dict[str, Counter[str]] = {}

    with (output_dir / "split_9group_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("split", "group_name", "instance_count"))
        writer.writeheader()
        for split_name in SPLIT_NAMES:
            counts: Counter[str] = Counter()
            for record in splits[split_name]:
                counts.update(record.group_counts)
            split_counts[split_name] = counts
            for group_name in groups:
                writer.writerow(
                    {
                        "split": split_name,
                        "group_name": group_name,
                        "instance_count": counts[group_name],
                    }
                )

    with (output_dir / "image_primary_groups.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("split", "image_basename", "primary_group"))
        writer.writeheader()
        for split_name in SPLIT_NAMES:
            for record in splits[split_name]:
                writer.writerow(
                    {
                        "split": split_name,
                        "image_basename": record.basename,
                        "primary_group": record.primary_group,
                    }
                )

    plot_split_distribution(split_counts, output_dir / "split_9group_distribution.png")


def plot_split_distribution(split_counts: dict[str, Counter[str]], output_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        warnings.warn(f"matplotlib is unavailable; skip plot: {exc}", stacklevel=2)
        return

    groups = group_order()
    x = np.arange(len(groups))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for idx, split_name in enumerate(SPLIT_NAMES):
        offsets = x + (idx - 1) * width
        values = [split_counts.get(split_name, Counter())[group_name] for group_name in groups]
        ax.bar(offsets, values, width=width, label=split_name)

    ax.set_xlabel("9 subgroup")
    ax.set_ylabel("Instance count")
    ax.set_title("9-subgroup distribution by split")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=35, ha="right")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    instances = collect_instances(args.data_dir)
    if not instances:
        raise RuntimeError(f"No valid defect annotations found in {args.data_dir}.")

    grouped_instances = assign_groups(instances)
    records = build_image_records(grouped_instances)
    splits = greedy_group_stratified_split(
        records,
        ratios={
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        seed=args.seed,
    )
    write_splits(splits, args.output_split_dir)
    write_stats(splits, args.output_stats_dir)


if __name__ == "__main__":
    main()
