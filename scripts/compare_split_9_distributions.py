#!/usr/bin/env python3
"""Compare 9-subgroup instance distributions between two split directories."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("Crack", "Spalling", "Water stain")
SIZES = ("small", "medium", "large")
SPLITS = ("train", "val", "test")
SCOPES = ("total", *SPLITS)
GROUPS = tuple(f"{size}_{label}" for label in CLASSES for size in SIZES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--split_a", type=Path, default=Path("data/archive/splits_9"))
    parser.add_argument("--split_b", type=Path, default=Path("data/archive/splits_9b"))
    parser.add_argument("--label_a", default="splits_9")
    parser.add_argument("--label_b", default="splits_9b")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/dataset_stats_9/splits_9_vs_9b"),
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def polygon_area(points: list[list[float]]) -> float:
    return abs(
        sum(
            float(point[0]) * float(points[(index + 1) % len(points)][1])
            - float(points[(index + 1) % len(points)][0]) * float(point[1])
            for index, point in enumerate(points)
        )
    ) * 0.5


def collect_instances(data_dir: Path) -> list[tuple[str, str, float]]:
    instances: list[tuple[str, str, float]] = []
    for annotation_path in sorted(data_dir.glob("*.json")):
        with annotation_path.open("r", encoding="utf-8") as file:
            annotation = json.load(file)
        for shape in annotation.get("shapes", []):
            label = shape.get("label")
            points = shape.get("points") or []
            if label not in CLASSES or len(points) < 3:
                continue
            area = polygon_area(points)
            if area > 0:
                instances.append((annotation_path.stem, label, area))
    if not instances:
        raise RuntimeError(f"No valid target instances found in {data_dir}.")
    return instances


def assign_subgroups(
    instances: list[tuple[str, str, float]],
) -> dict[str, Counter[str]]:
    by_class: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for instance in instances:
        by_class[instance[1]].append(instance)

    per_image: dict[str, Counter[str]] = defaultdict(Counter)
    for label in CLASSES:
        ordered = sorted(by_class[label], key=lambda item: (item[2], item[0]))
        count = len(ordered)
        small_end, medium_end = count // 3, (2 * count) // 3
        for rank, (basename, _, _) in enumerate(ordered):
            size = "small" if rank < small_end else "medium" if rank < medium_end else "large"
            per_image[basename][f"{size}_{label}"] += 1
    return dict(per_image)


def read_splits(split_dir: Path) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    for split in SPLITS:
        path = split_dir / f"{split}.txt"
        names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate basename inside {path}.")
        for name in names:
            if name in seen:
                raise ValueError(f"{name} appears in both {seen[name]} and {split} in {split_dir}.")
            seen[name] = split
        result[split] = names
    return result


def count_distribution(
    splits: dict[str, list[str]],
    per_image: dict[str, Counter[str]],
) -> dict[str, Counter[str]]:
    counts = {scope: Counter() for scope in SCOPES}
    for split, names in splits.items():
        missing = [name for name in names if name not in per_image]
        if missing:
            raise ValueError(f"{len(missing)} split entries have no valid target instances; examples={missing[:5]}")
        for name in names:
            counts[split].update(per_image[name])
            counts["total"].update(per_image[name])
    return counts


def display_group(group: str) -> str:
    size, label = group.split("_", 1)
    return f"{size}\n{label}"


def draw_radar(
    ax: plt.Axes,
    scope: str,
    counts_a: dict[str, Counter[str]],
    counts_b: dict[str, Counter[str]],
    label_a: str,
    label_b: str,
) -> None:
    angles = np.linspace(0, 2 * np.pi, len(GROUPS), endpoint=False).tolist()
    angles += angles[:1]
    values_a = [counts_a[scope][group] for group in GROUPS]
    values_b = [counts_b[scope][group] for group in GROUPS]
    values_a += values_a[:1]
    values_b += values_b[:1]

    ax.plot(angles, values_a, linewidth=2, label=label_a)
    ax.fill(angles, values_a, alpha=0.10)
    ax.plot(angles, values_b, linewidth=2, label=label_b)
    ax.fill(angles, values_b, alpha=0.10)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([display_group(group) for group in GROUPS], fontsize=8)
    ax.set_ylim(bottom=0)
    ax.set_title(f"9-Subgroup Distribution: {scope}", pad=18)
    ax.grid(alpha=0.35)


def save_outputs(
    output_dir: Path,
    counts_a: dict[str, Counter[str]],
    counts_b: dict[str, Counter[str]],
    label_a: str,
    label_b: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "distribution_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("scope", "subgroup", label_a, label_b, "difference", "change_percent"))
        for scope in SCOPES:
            for group in GROUPS:
                value_a = counts_a[scope][group]
                value_b = counts_b[scope][group]
                change = "" if value_a == 0 else f"{(value_b - value_a) / value_a * 100:.6f}"
                writer.writerow((scope, group, value_a, value_b, value_b - value_a, change))

    for scope in SCOPES:
        fig, ax = plt.subplots(figsize=(10, 9), subplot_kw={"projection": "polar"})
        draw_radar(ax, scope, counts_a, counts_b, label_a, label_b)
        ax.legend(loc="upper right", bbox_to_anchor=(1.22, 1.12))
        fig.tight_layout()
        fig.savefig(output_dir / f"radar_{scope}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(17, 15), subplot_kw={"projection": "polar"})
    for ax, scope in zip(axes.flat, SCOPES):
        draw_radar(ax, scope, counts_a, counts_b, label_a, label_b)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_dir / "radar_overview.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def print_comparison(
    counts_a: dict[str, Counter[str]],
    counts_b: dict[str, Counter[str]],
    label_a: str,
    label_b: str,
) -> None:
    for scope in SCOPES:
        print(f"\n[{scope}]")
        print(f"{'subgroup':<24}{label_a:>12}{label_b:>12}{'difference':>12}")
        for group in GROUPS:
            value_a, value_b = counts_a[scope][group], counts_b[scope][group]
            print(f"{group:<24}{value_a:>12}{value_b:>12}{value_b - value_a:>12}")
        total_a = sum(counts_a[scope].values())
        total_b = sum(counts_b[scope].values())
        print(f"{'TOTAL':<24}{total_a:>12}{total_b:>12}{total_b - total_a:>12}")


def main() -> None:
    args = parse_args()
    data_dir = resolve(args.data_dir)
    split_a = resolve(args.split_a)
    split_b = resolve(args.split_b)
    output_dir = resolve(args.output_dir)

    per_image = assign_subgroups(collect_instances(data_dir))
    counts_a = count_distribution(read_splits(split_a), per_image)
    counts_b = count_distribution(read_splits(split_b), per_image)
    print_comparison(counts_a, counts_b, args.label_a, args.label_b)
    save_outputs(output_dir, counts_a, counts_b, args.label_a, args.label_b)
    print(f"\nSaved comparison tables and radar charts to: {output_dir}")


if __name__ == "__main__":
    main()
