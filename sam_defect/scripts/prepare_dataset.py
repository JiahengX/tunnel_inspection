#!/usr/bin/env python3
"""Prepare Labelme tunnel defect data for SAM1 baseline evaluation."""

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
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class ImageRecord:
    basename: str
    image_path: Path
    json_path: Path
    class_counts: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter Labelme tunnel defect annotations and create stratified splits."
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--output_split_dir", type=Path, default=Path("data/derived/sam/splits"))
    parser.add_argument("--output_stats_dir", type=Path, default=Path("outputs/dataset_stats"))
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


def count_valid_shapes(annotation: dict, json_path: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for shape in annotation.get("shapes", []):
        label = shape.get("label")
        points = shape.get("points") or []
        if label not in DEFECT_LABELS:
            continue
        if len(points) < 3:
            warnings.warn(f"Ignore invalid polygon in {json_path}: label={label}", stacklevel=2)
            continue
        counts[label] += 1
    return dict(counts)


def collect_records(data_dir: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for json_path in sorted(data_dir.glob("*.json")):
        basename = json_path.stem
        image_path = find_image_path(data_dir, basename)
        if image_path is None:
            warnings.warn(f"Missing image for annotation {json_path}", stacklevel=2)
            continue

        annotation = load_json(json_path)
        if annotation is None:
            continue

        class_counts = count_valid_shapes(annotation, json_path)
        if not class_counts:
            continue

        records.append(
            ImageRecord(
                basename=basename,
                image_path=image_path,
                json_path=json_path,
                class_counts=class_counts,
            )
        )
    return records


def write_label_distribution(records: list[ImageRecord], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    instance_counts: Counter[str] = Counter()
    image_counts: Counter[str] = Counter()

    for record in records:
        instance_counts.update(record.class_counts)
        for class_name, count in record.class_counts.items():
            if count > 0:
                image_counts[class_name] += 1

    total_instances = sum(instance_counts.values())
    csv_path = output_dir / "label_distribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=("class_name", "instance_count", "image_count", "ratio"),
        )
        writer.writeheader()
        for class_name in DEFECT_LABELS:
            count = instance_counts[class_name]
            ratio = count / total_instances if total_instances else 0.0
            writer.writerow(
                {
                    "class_name": class_name,
                    "instance_count": count,
                    "image_count": image_counts[class_name],
                    "ratio": f"{ratio:.6f}",
                }
            )

    plot_label_distribution(instance_counts, output_dir / "label_distribution.png")


def plot_label_distribution(instance_counts: Counter[str], output_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        warnings.warn(f"matplotlib is unavailable; skip plot: {exc}", stacklevel=2)
        return

    labels = list(DEFECT_LABELS)
    counts = [instance_counts[label] for label in labels]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(labels, counts, color="#4C78A8")
    ax.set_xlabel("Class")
    ax.set_ylabel("Instance count")
    ax.set_title("Tunnel defect label distribution")
    ax.bar_label(bars, padding=3)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    fig.autofmt_xdate(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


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


def record_priority(
    record: ImageRecord,
    class_totals: Counter[str],
    rng: random.Random,
) -> tuple[float, int, int, float]:
    present_labels = [label for label, count in record.class_counts.items() if count > 0]
    rare_score = sum(1.0 / max(class_totals[label], 1) for label in present_labels)
    return (
        -rare_score,
        -len(present_labels),
        -sum(record.class_counts.values()),
        rng.random(),
    )


def choose_split(
    record: ImageRecord,
    split_counts: dict[str, Counter[str]],
    split_items: dict[str, list[ImageRecord]],
    target_counts: dict[str, dict[str, float]],
    target_sizes: dict[str, int],
) -> str:
    candidates = [name for name in SPLIT_NAMES if len(split_items[name]) < target_sizes[name]]
    if not candidates:
        raise RuntimeError("No split has remaining capacity.")

    def score(split_name: str) -> tuple[float, float, int]:
        class_deficit = 0.0
        for class_name, count in record.class_counts.items():
            target = max(target_counts[split_name][class_name], 1e-6)
            current = split_counts[split_name][class_name]
            class_deficit += count * (target - current) / target
        size_deficit = target_sizes[split_name] - len(split_items[split_name])
        return (class_deficit, size_deficit, -SPLIT_NAMES.index(split_name))

    return max(candidates, key=score)


def greedy_stratified_split(
    records: list[ImageRecord],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[ImageRecord]]:
    rng = random.Random(seed)
    class_totals: Counter[str] = Counter()
    for record in records:
        class_totals.update(record.class_counts)

    ordered_records = sorted(records, key=lambda record: record_priority(record, class_totals, rng))
    target_sizes = target_split_sizes(len(records), ratios)
    target_counts = {
        split_name: {
            class_name: class_totals[class_name] * ratios[split_name]
            for class_name in DEFECT_LABELS
        }
        for split_name in SPLIT_NAMES
    }

    split_items: dict[str, list[ImageRecord]] = {name: [] for name in SPLIT_NAMES}
    split_counts: dict[str, Counter[str]] = {name: Counter() for name in SPLIT_NAMES}

    for record in ordered_records:
        split_name = choose_split(record, split_counts, split_items, target_counts, target_sizes)
        split_items[split_name].append(record)
        split_counts[split_name].update(record.class_counts)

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


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    records = collect_records(args.data_dir)
    if not records:
        raise RuntimeError(f"No valid defect annotations found in {args.data_dir}.")

    write_label_distribution(records, args.output_stats_dir)
    splits = greedy_stratified_split(
        records,
        ratios={
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        seed=args.seed,
    )
    write_splits(splits, args.output_split_dir)


if __name__ == "__main__":
    main()
