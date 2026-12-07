#!/usr/bin/env python3
"""Build a leak-free dataset by merging and removing exact duplicate images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_NAMES = ("train", "val", "test")
TARGET_LABELS = ("Crack", "Spalling", "Water stain")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


@dataclass(frozen=True)
class DuplicateEntry:
    group_id: str
    image_name: str
    annotation_name: str
    split: str
    class_counts: Counter[str]

    @property
    def basename(self) -> str:
        return Path(self.image_name).stem


@dataclass(frozen=True)
class MergedAnnotation:
    annotation: dict
    class_counts: Counter[str]
    source_shape_count: int
    merged_shape_count: int


@dataclass(frozen=True)
class CleanupDecision:
    group_id: str
    keep: DuplicateEntry
    remove: tuple[DuplicateEntry, ...]
    original_splits: tuple[str, ...]
    merged: MergedAnnotation
    reason: str


@dataclass(frozen=True)
class ShapeMatchThresholds:
    iou: float
    containment: float
    centroid: float


@dataclass(frozen=True)
class MaskGeometry:
    center_x: float
    center_y: float
    scale: float
    x1: int
    y1: int
    x2: int
    y2: int
    area: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary_csv",
        type=Path,
        default=Path("outputs/dataset_stats_9/exact_duplicate_group_summary.csv"),
    )
    parser.add_argument(
        "--details_csv",
        type=Path,
        default=Path("outputs/dataset_stats_9/exact_duplicate_groups.csv"),
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--split_dir", type=Path, default=Path("data/archive/splits_9"))
    parser.add_argument(
        "--output_data_dir",
        type=Path,
        default=Path("data/derived/dedup/data"),
        help="Independent dataset containing one image and merged JSON per exact group.",
    )
    parser.add_argument(
        "--output_split_dir",
        type=Path,
        default=Path("data/derived/dedup/splits"),
    )
    parser.add_argument(
        "--log_csv",
        type=Path,
        default=Path("outputs/dataset_stats_9/exact_duplicate_cleanup_log.csv"),
    )
    parser.add_argument(
        "--shape_iou_threshold",
        type=float,
        default=0.50,
        help="Match same-class instances whose mask IoU reaches this value.",
    )
    parser.add_argument(
        "--shape_containment_threshold",
        type=float,
        default=0.80,
        help="Alternative match threshold for the covered fraction of the smaller mask.",
    )
    parser.add_argument(
        "--shape_centroid_threshold",
        type=float,
        default=0.50,
        help="Maximum normalized centroid distance used with containment matching.",
    )
    parser.add_argument(
        "--union_polygon_tolerance",
        type=float,
        default=1.0,
        help="Pixel tolerance used to simplify polygonized mask unions.",
    )
    parser.add_argument(
        "--tie_tolerance",
        type=float,
        default=1e-9,
        help="Distribution-score difference treated as a train/val tie.",
    )
    parser.add_argument(
        "--image_mode",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="Hard links save local disk space; copy creates independent image bytes.",
    )
    parser.add_argument(
        "--cross_split_only",
        action="store_true",
        help="Keep same-split duplicates; default cleans every exact duplicate group.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing generated output directories.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Create output data and split directories; default is dry-run.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def read_csv(path: Path) -> tuple[list[dict[str, str]], set[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader), set(reader.fieldnames or [])


def require_fields(path: Path, fields: set[str], required: set[str]) -> None:
    missing = required - fields
    if missing:
        raise ValueError(f"{path} is missing required fields: {sorted(missing)}")


def read_split_files(split_dir: Path) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    for split in SPLIT_NAMES:
        path = split_dir / f"{split}.txt"
        names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate basename inside {path}.")
        for name in names:
            if name in seen:
                raise ValueError(f"{name} appears in both {seen[name]} and {split}.")
            seen[name] = split
        splits[split] = names
    return splits


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        annotation = json.load(file)
    if not isinstance(annotation.get("shapes", []), list):
        raise ValueError(f"Invalid Labelme shapes in {path}.")
    return annotation


def valid_target_shape(shape: dict) -> bool:
    points = shape.get("points") or []
    return shape.get("label") in TARGET_LABELS and len(points) >= 3


def class_counts_from_annotation(annotation: dict) -> Counter[str]:
    return Counter(
        shape["label"] for shape in annotation.get("shapes", []) if valid_target_shape(shape)
    )


def class_counts_from_json(path: Path) -> Counter[str]:
    return class_counts_from_annotation(load_json(path))


def find_image(data_dir: Path, basename: str) -> Path:
    existing_by_file: dict[tuple[int, int], Path] = {}
    for suffix in IMAGE_SUFFIXES:
        path = data_dir / f"{basename}{suffix}"
        if path.is_file():
            stat = path.stat()
            existing_by_file.setdefault((stat.st_dev, stat.st_ino), path)
    existing = list(existing_by_file.values())
    if len(existing) != 1:
        raise FileNotFoundError(
            f"Expected exactly one image for {basename}, found {[str(path) for path in existing]}."
        )
    return existing[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_leaf_name(value: str, field: str) -> None:
    if not value or Path(value).name != value:
        raise ValueError(f"Unsafe {field}: {value!r}")


def load_duplicate_groups(
    summary_csv: Path,
    details_csv: Path,
    data_dir: Path,
    splits: dict[str, list[str]],
    cross_split_only: bool,
) -> dict[str, list[DuplicateEntry]]:
    summary_rows, summary_fields = read_csv(summary_csv)
    detail_rows, detail_fields = read_csv(details_csv)
    require_fields(summary_csv, summary_fields, {"group_id", "cross_split"})
    require_fields(details_csv, detail_fields, {"group_id", "image_name", "annotation_name", "split"})
    selected_ids = {
        row["group_id"]
        for row in summary_rows
        if not cross_split_only or parse_bool(row["cross_split"])
    }
    split_sets = {split: set(names) for split, names in splits.items()}
    groups: dict[str, list[DuplicateEntry]] = defaultdict(list)
    seen_images: set[str] = set()
    for row in detail_rows:
        group_id = row["group_id"]
        if group_id not in selected_ids:
            continue
        image_name = row["image_name"].strip()
        annotation_name = row["annotation_name"].strip()
        split = row["split"].strip()
        validate_leaf_name(image_name, "image_name")
        validate_leaf_name(annotation_name, "annotation_name")
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unsupported split {split!r} in {group_id}.")
        if image_name in seen_images:
            raise ValueError(f"Image {image_name} appears in multiple duplicate entries.")
        seen_images.add(image_name)
        image_path = data_dir / image_name
        annotation_path = data_dir / annotation_name
        if not image_path.is_file() or not annotation_path.is_file():
            raise FileNotFoundError(f"Missing pair for {group_id}: {image_path}, {annotation_path}")
        if image_path.stem != annotation_path.stem:
            raise ValueError(f"Mismatched image/JSON pair: {image_name}, {annotation_name}")
        if image_path.stem not in split_sets[split]:
            raise ValueError(f"{image_path.stem} is not listed in {split}.txt.")
        groups[group_id].append(
            DuplicateEntry(
                group_id,
                image_name,
                annotation_name,
                split,
                class_counts_from_json(annotation_path),
            )
        )
    if selected_ids - groups.keys():
        raise ValueError(f"Groups missing from details CSV: {sorted(selected_ids - groups.keys())}")
    for group_id, entries in groups.items():
        if len(entries) < 2:
            raise ValueError(f"{group_id} contains fewer than two files.")
        if len({sha256(data_dir / entry.image_name) for entry in entries}) != 1:
            raise ValueError(f"{group_id} contains images with different SHA256 values.")
    return dict(groups)


def polygon_mask(shape: dict, height: int, width: int) -> np.ndarray:
    points = np.asarray(shape.get("points") or [], dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
        raise ValueError(f"Invalid polygon points for label {shape.get('label')!r}.")
    points = np.rint(points).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    mask = Image.new("1", (width, height), 0)
    ImageDraw.Draw(mask).polygon([tuple(point) for point in points.tolist()], fill=1)
    return np.asarray(mask, dtype=np.uint8)


def mask_overlap_metrics(
    first: np.ndarray,
    second: np.ndarray,
    first_geometry: MaskGeometry,
    second_geometry: MaskGeometry,
) -> tuple[float, float]:
    x1 = max(first_geometry.x1, second_geometry.x1)
    y1 = max(first_geometry.y1, second_geometry.y1)
    x2 = min(first_geometry.x2, second_geometry.x2)
    y2 = min(first_geometry.y2, second_geometry.y2)
    intersection = 0
    if x1 < x2 and y1 < y2:
        intersection = np.count_nonzero(first[y1:y2, x1:x2] & second[y1:y2, x1:x2])
    union = first_geometry.area + second_geometry.area - intersection
    smaller = min(first_geometry.area, second_geometry.area)
    iou = intersection / union if union else 0.0
    containment = intersection / smaller if smaller else 0.0
    return iou, containment


def mask_geometry(mask: np.ndarray) -> MaskGeometry:
    rows, columns = np.nonzero(mask)
    if not len(rows):
        return MaskGeometry(0.0, 0.0, 1.0, 0, 0, 0, 0, 0)
    x1, x2 = int(columns.min()), int(columns.max()) + 1
    y1, y2 = int(rows.min()), int(rows.max()) + 1
    return MaskGeometry(
        float(columns.mean()),
        float(rows.mean()),
        float(max(x2 - x1, y2 - y1, 1)),
        x1,
        y1,
        x2,
        y2,
        len(rows),
    )


def normalized_centroid_distance(first: MaskGeometry, second: MaskGeometry) -> float:
    distance = np.hypot(first.center_x - second.center_x, first.center_y - second.center_y)
    return float(distance / max(first.scale, second.scale))


def match_metrics(
    first: np.ndarray,
    second: np.ndarray,
    first_geometry: MaskGeometry,
    second_geometry: MaskGeometry,
    thresholds: ShapeMatchThresholds,
) -> tuple[bool, float, float, float]:
    iou, containment = mask_overlap_metrics(
        first, second, first_geometry, second_geometry
    )
    centroid = normalized_centroid_distance(first_geometry, second_geometry)
    matched = iou >= thresholds.iou or (
        containment >= thresholds.containment and centroid <= thresholds.centroid
    )
    return matched, iou, containment, centroid


def polygon_area(points: list[tuple[int, int]]) -> float:
    return abs(
        sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(points, points[1:] + points[:1])
        )
    ) / 2.0


def remove_collinear_points(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(points) < 3:
        return points
    simplified = []
    for index, current in enumerate(points):
        previous = points[index - 1]
        following = points[(index + 1) % len(points)]
        if (current[0] - previous[0]) * (following[1] - current[1]) == (
            current[1] - previous[1]
        ) * (following[0] - current[0]):
            continue
        simplified.append(current)
    return simplified


def simplify_open_path(
    points: list[tuple[int, int]], tolerance: float
) -> list[tuple[int, int]]:
    if len(points) <= 2 or tolerance <= 0:
        return points
    coordinates = np.asarray(points, dtype=np.float64)
    keep = {0, len(points) - 1}
    pending = [(0, len(points) - 1)]
    while pending:
        start, end = pending.pop()
        if end <= start + 1:
            continue
        segment = coordinates[end] - coordinates[start]
        candidates = coordinates[start + 1 : end]
        if np.allclose(segment, 0):
            distances = np.linalg.norm(candidates - coordinates[start], axis=1)
        else:
            offsets = candidates - coordinates[start]
            cross_products = segment[0] * offsets[:, 1] - segment[1] * offsets[:, 0]
            distances = np.abs(cross_products) / np.linalg.norm(segment)
        relative_index = int(np.argmax(distances))
        if distances[relative_index] <= tolerance:
            continue
        index = start + 1 + relative_index
        keep.add(index)
        pending.extend(((start, index), (index, end)))
    return [points[index] for index in sorted(keep)]


def simplify_closed_polygon(
    points: list[tuple[int, int]], tolerance: float
) -> list[tuple[int, int]]:
    points = remove_collinear_points(points)
    if len(points) <= 3 or tolerance <= 0:
        return points
    coordinates = np.asarray(points, dtype=np.float64)
    anchor = min(range(len(points)), key=points.__getitem__)
    points = points[anchor:] + points[:anchor]
    coordinates = np.asarray(points, dtype=np.float64)
    opposite = int(np.argmax(np.sum((coordinates - coordinates[0]) ** 2, axis=1)))
    first = simplify_open_path(points[: opposite + 1], tolerance)
    second = simplify_open_path(points[opposite:] + [points[0]], tolerance)
    simplified = first[:-1] + second[:-1]
    return simplified if len(simplified) >= 3 else points


def mask_outer_polygon(mask: np.ndarray, tolerance: float) -> list[list[float]]:
    mask = mask.astype(bool, copy=False)
    above = np.zeros_like(mask)
    below = np.zeros_like(mask)
    left = np.zeros_like(mask)
    right = np.zeros_like(mask)
    above[1:] = mask[:-1]
    below[:-1] = mask[1:]
    left[:, 1:] = mask[:, :-1]
    right[:, :-1] = mask[:, 1:]

    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for row, column in np.argwhere(mask & ~above):
        edges.append(((int(column), int(row)), (int(column + 1), int(row))))
    for row, column in np.argwhere(mask & ~right):
        edges.append(((int(column + 1), int(row)), (int(column + 1), int(row + 1))))
    for row, column in np.argwhere(mask & ~below):
        edges.append(((int(column + 1), int(row + 1)), (int(column), int(row + 1))))
    for row, column in np.argwhere(mask & ~left):
        edges.append(((int(column), int(row + 1)), (int(column), int(row))))

    outgoing: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    unused = set(edges)
    for start, end in edges:
        outgoing[start].append(end)
    for ends in outgoing.values():
        ends.sort()

    loops: list[list[tuple[int, int]]] = []
    while unused:
        start_edge = min(unused)
        start, current = start_edge
        unused.remove(start_edge)
        loop = [start]
        while current != start:
            loop.append(current)
            candidates = [end for end in outgoing.get(current, []) if (current, end) in unused]
            if not candidates:
                break
            next_point = candidates[0]
            unused.remove((current, next_point))
            current = next_point
        if current == start and len(loop) >= 3:
            loops.append(simplify_closed_polygon(loop, tolerance))
    if not loops:
        raise ValueError("Could not extract a polygon from a non-empty merged mask.")
    polygon = max(loops, key=polygon_area)
    return [[float(x), float(y)] for x, y in polygon]


def merged_shape(template: dict, mask: np.ndarray, tolerance: float) -> dict:
    shape = dict(template)
    shape["points"] = mask_outer_polygon(mask, tolerance)
    shape["shape_type"] = "polygon"
    return shape


def merge_group_annotations(
    entries: list[DuplicateEntry],
    keep: DuplicateEntry,
    data_dir: Path,
    thresholds: ShapeMatchThresholds,
    union_polygon_tolerance: float,
) -> MergedAnnotation:
    try:
        with Image.open(data_dir / keep.image_name) as image:
            width, height = image.size
    except OSError as exc:
        raise FileNotFoundError(f"Cannot read {data_dir / keep.image_name}.") from exc
    base = load_json(data_dir / keep.annotation_name)
    canonical_non_targets = [shape for shape in base.get("shapes", []) if not valid_target_shape(shape)]
    merged: list[tuple[dict, np.ndarray, bool]] = []
    source_shape_count = 0
    ordered_entries = [
        keep,
        *sorted((entry for entry in entries if entry != keep), key=lambda entry: entry.image_name),
    ]
    for entry_index, entry in enumerate(ordered_entries):
        annotation = load_json(data_dir / entry.annotation_name)
        declared_size = (annotation.get("imageHeight"), annotation.get("imageWidth"))
        if all(value is not None for value in declared_size) and declared_size != (height, width):
            raise ValueError(
                f"Image-size mismatch in {entry.annotation_name}: {declared_size} != {(height, width)}"
            )
        candidates: list[tuple[dict, np.ndarray]] = []
        for shape in annotation.get("shapes", []):
            if not valid_target_shape(shape):
                continue
            source_shape_count += 1
            candidate = dict(shape)
            candidate["shape_type"] = candidate.get("shape_type") or "polygon"
            candidate_mask = polygon_mask(candidate, height, width)
            if not np.any(candidate_mask):
                continue
            candidates.append((candidate, candidate_mask))
        if entry_index == 0:
            merged.extend((shape, mask, False) for shape, mask in candidates)
            continue

        possible_matches = []
        merged_geometries = [mask_geometry(mask) for _, mask, _ in merged]
        candidate_geometries = [mask_geometry(mask) for _, mask in candidates]
        for merged_index, (existing, existing_mask, _) in enumerate(merged):
            for candidate_index, (candidate, candidate_mask) in enumerate(candidates):
                if existing.get("label") != candidate.get("label"):
                    continue
                matched, iou, containment, centroid = match_metrics(
                    existing_mask,
                    candidate_mask,
                    merged_geometries[merged_index],
                    candidate_geometries[candidate_index],
                    thresholds,
                )
                if matched:
                    possible_matches.append(
                        (-iou, -containment, centroid, merged_index, candidate_index)
                    )

        used_merged: set[int] = set()
        used_candidates: set[int] = set()
        for _, _, _, merged_index, candidate_index in sorted(possible_matches):
            if merged_index in used_merged or candidate_index in used_candidates:
                continue
            existing, existing_mask, _ = merged[merged_index]
            _, candidate_mask = candidates[candidate_index]
            union_mask = existing_mask | candidate_mask
            merged[merged_index] = (existing, union_mask, True)
            used_merged.add(merged_index)
            used_candidates.add(candidate_index)
        merged.extend(
            (shape, mask, False)
            for index, (shape, mask) in enumerate(candidates)
            if index not in used_candidates
        )
    output = dict(base)
    output["imagePath"] = keep.image_name
    output["imageHeight"] = height
    output["imageWidth"] = width
    output["shapes"] = canonical_non_targets + [
        merged_shape(shape, mask, union_polygon_tolerance) if was_merged else shape
        for shape, mask, was_merged in merged
    ]
    return MergedAnnotation(
        output,
        class_counts_from_annotation(output),
        source_shape_count,
        len(merged),
    )


def dataset_stats(data_dir: Path, splits: dict[str, list[str]]) -> tuple[Counter[str], dict[str, Counter[str]]]:
    image_counts = Counter({split: len(names) for split, names in splits.items()})
    class_counts = {split: Counter() for split in SPLIT_NAMES}
    for split, names in splits.items():
        for basename in names:
            annotation_path = data_dir / f"{basename}.json"
            if not annotation_path.is_file():
                raise FileNotFoundError(f"Missing annotation: {annotation_path}")
            find_image(data_dir, basename)
            class_counts[split].update(class_counts_from_json(annotation_path))
    return image_counts, class_counts


def projected_group_stats(
    image_counts: Counter[str],
    class_counts: dict[str, Counter[str]],
    entries: list[DuplicateEntry],
    keep: DuplicateEntry,
    merged_counts: Counter[str],
) -> tuple[Counter[str], dict[str, Counter[str]]]:
    new_images = image_counts.copy()
    new_classes = {split: counts.copy() for split, counts in class_counts.items()}
    for entry in entries:
        new_images[entry.split] -= 1
        new_classes[entry.split].subtract(entry.class_counts)
    new_images[keep.split] += 1
    new_classes[keep.split].update(merged_counts)
    return new_images, new_classes


def distribution_score(
    image_counts: Counter[str],
    class_counts: dict[str, Counter[str]],
    original_images: Counter[str],
    original_classes: dict[str, Counter[str]],
) -> float:
    image_total = sum(image_counts.values())
    original_image_total = sum(original_images.values())
    score = sum(
        abs(image_counts[split] / image_total - original_images[split] / original_image_total)
        for split in SPLIT_NAMES
    )
    for label in TARGET_LABELS:
        total = sum(class_counts[split][label] for split in SPLIT_NAMES)
        original_total = sum(original_classes[split][label] for split in SPLIT_NAMES)
        if total and original_total:
            score += sum(
                abs(class_counts[split][label] / total - original_classes[split][label] / original_total)
                for split in SPLIT_NAMES
            ) / len(TARGET_LABELS)
    return score


def first_entry(entries: list[DuplicateEntry], split: str) -> DuplicateEntry:
    return min((entry for entry in entries if entry.split == split), key=lambda entry: entry.image_name)


def build_cleanup_plan(
    groups: dict[str, list[DuplicateEntry]],
    data_dir: Path,
    image_counts: Counter[str],
    class_counts: dict[str, Counter[str]],
    shape_match_thresholds: ShapeMatchThresholds,
    union_polygon_tolerance: float,
    tie_tolerance: float,
) -> tuple[list[CleanupDecision], Counter[str], dict[str, Counter[str]]]:
    original_images = image_counts.copy()
    original_classes = {split: counts.copy() for split, counts in class_counts.items()}
    projected_images = image_counts.copy()
    projected_classes = {split: counts.copy() for split, counts in class_counts.items()}
    decisions: list[CleanupDecision] = []

    def commit(group_id: str, entries: list[DuplicateEntry], keep: DuplicateEntry, reason: str) -> None:
        nonlocal projected_images, projected_classes
        merged = merge_group_annotations(
            entries, keep, data_dir, shape_match_thresholds, union_polygon_tolerance
        )
        projected_images, projected_classes = projected_group_stats(
            projected_images, projected_classes, entries, keep, merged.class_counts
        )
        decisions.append(
            CleanupDecision(
                group_id,
                keep,
                tuple(sorted((entry for entry in entries if entry != keep), key=lambda entry: entry.image_name)),
                tuple(sorted({entry.split for entry in entries})),
                merged,
                reason,
            )
        )

    ordered = sorted(groups.items())
    for group_id, entries in ordered:
        entry_splits = {entry.split for entry in entries}
        if "test" in entry_splits:
            commit(group_id, entries, first_entry(entries, "test"), "test priority")
        elif len(entry_splits) == 1:
            split = next(iter(entry_splits))
            commit(group_id, entries, first_entry(entries, split), "same split; first filename")

    for group_id, entries in ordered:
        entry_splits = {entry.split for entry in entries}
        if "test" in entry_splits or len(entry_splits) == 1:
            continue
        options = []
        for split in ("val", "train"):
            if split not in entry_splits:
                continue
            keep = first_entry(entries, split)
            merged = merge_group_annotations(
                entries, keep, data_dir, shape_match_thresholds, union_polygon_tolerance
            )
            images, classes = projected_group_stats(
                projected_images, projected_classes, entries, keep, merged.class_counts
            )
            options.append(
                (
                    distribution_score(images, classes, original_images, original_classes),
                    0 if split == "val" else 1,
                    keep.image_name,
                    keep,
                    merged,
                    images,
                    classes,
                )
            )
        options.sort(key=lambda item: item[:3])
        best = options[0]
        if len(options) > 1 and abs(options[0][0] - options[1][0]) <= tie_tolerance:
            best = next((item for item in options if item[3].split == "val"), best)
            reason = "distribution tie; val tie-break"
        else:
            reason = f"lowest split/class distribution error ({best[0]:.12g})"
        _, _, _, keep, merged, projected_images, projected_classes = best
        decisions.append(
            CleanupDecision(
                group_id,
                keep,
                tuple(sorted((entry for entry in entries if entry != keep), key=lambda entry: entry.image_name)),
                tuple(sorted(entry_splits)),
                merged,
                reason,
            )
        )
    decisions.sort(key=lambda decision: decision.group_id)
    return decisions, projected_images, projected_classes


def projected_splits(splits: dict[str, list[str]], decisions: list[CleanupDecision]) -> dict[str, list[str]]:
    removed = {entry.basename for decision in decisions for entry in decision.remove}
    return {split: [name for name in names if name not in removed] for split, names in splits.items()}


def write_cleanup_log(path: Path, decisions: list[CleanupDecision], apply: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "mode", "group_id", "original_splits", "keep_split", "keep_image", "keep_json",
        "excluded_splits", "excluded_images", "excluded_jsons", "source_target_shapes",
        "merged_target_shapes", "merged_crack", "merged_spalling", "merged_water_stain", "reason",
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for decision in decisions:
            writer.writerow(
                {
                    "mode": "apply" if apply else "dry-run",
                    "group_id": decision.group_id,
                    "original_splits": "|".join(decision.original_splits),
                    "keep_split": decision.keep.split,
                    "keep_image": decision.keep.image_name,
                    "keep_json": decision.keep.annotation_name,
                    "excluded_splits": "|".join(entry.split for entry in decision.remove),
                    "excluded_images": "|".join(entry.image_name for entry in decision.remove),
                    "excluded_jsons": "|".join(entry.annotation_name for entry in decision.remove),
                    "source_target_shapes": decision.merged.source_shape_count,
                    "merged_target_shapes": decision.merged.merged_shape_count,
                    "merged_crack": decision.merged.class_counts["Crack"],
                    "merged_spalling": decision.merged.class_counts["Spalling"],
                    "merged_water_stain": decision.merged.class_counts["Water stain"],
                    "reason": decision.reason,
                }
            )


def print_plan(decisions: list[CleanupDecision]) -> None:
    for decision in decisions:
        excluded = ", ".join(f"{entry.image_name} [{entry.split}]" for entry in decision.remove)
        print(
            f"{decision.group_id}: keep {decision.keep.image_name} [{decision.keep.split}]; "
            f"exclude {excluded}; shapes {decision.merged.source_shape_count} -> "
            f"{decision.merged.merged_shape_count}; reason={decision.reason}"
        )


def print_stats(title: str, image_counts: Counter[str], class_counts: dict[str, Counter[str]]) -> None:
    print(f"\n{title}")
    print("split,images,Crack,Spalling,Water stain,total_instances")
    for split in SPLIT_NAMES:
        counts = class_counts[split]
        print(
            f"{split},{image_counts[split]},{counts['Crack']},{counts['Spalling']},"
            f"{counts['Water stain']},{sum(counts.values())}"
        )


def link_or_copy(source: Path, destination: Path, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(source, destination)
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def build_output_data(
    source_data_dir: Path,
    stage_data_dir: Path,
    new_splits: dict[str, list[str]],
    decisions: list[CleanupDecision],
    image_mode: str,
) -> None:
    merged_by_basename = {decision.keep.basename: decision for decision in decisions}
    all_names = [name for split in SPLIT_NAMES for name in new_splits[split]]
    for basename in all_names:
        image_path = find_image(source_data_dir, basename)
        annotation_path = source_data_dir / f"{basename}.json"
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing annotation: {annotation_path}")
        link_or_copy(image_path, stage_data_dir / image_path.name, image_mode)
        decision = merged_by_basename.get(basename)
        annotation = load_json(annotation_path) if decision is None else decision.merged.annotation
        annotation = dict(annotation)
        annotation["imagePath"] = image_path.name
        (stage_data_dir / f"{basename}.json").write_text(
            json.dumps(annotation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def write_splits(stage_split_dir: Path, splits: dict[str, list[str]]) -> None:
    for split in SPLIT_NAMES:
        (stage_split_dir / f"{split}.txt").write_text(
            "".join(f"{name}\n" for name in splits[split]), encoding="utf-8"
        )


def exact_duplicates(data_dir: Path, splits: dict[str, list[str]]) -> dict[str, list[tuple[str, str]]]:
    by_hash: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split, names in splits.items():
        for basename in names:
            image_path = find_image(data_dir, basename)
            by_hash[sha256(image_path)].append((split, image_path.name))
    return {digest: entries for digest, entries in by_hash.items() if len(entries) > 1}


def replace_generated_directory(stage: Path, destination: Path, overwrite: bool) -> Path | None:
    backup = None
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"{destination} exists; pass --overwrite to replace it.")
        backup = destination.with_name(f".{destination.name}.backup")
        if backup.exists():
            shutil.rmtree(backup)
        destination.replace(backup)
    stage.replace(destination)
    return backup


def apply_cleanup(
    source_data_dir: Path,
    output_data_dir: Path,
    output_split_dir: Path,
    new_splits: dict[str, list[str]],
    decisions: list[CleanupDecision],
    image_mode: str,
    overwrite: bool,
) -> None:
    output_data_dir.parent.mkdir(parents=True, exist_ok=True)
    output_split_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_data = Path(tempfile.mkdtemp(prefix=f".{output_data_dir.name}.", dir=output_data_dir.parent))
    stage_splits = Path(tempfile.mkdtemp(prefix=f".{output_split_dir.name}.", dir=output_split_dir.parent))
    data_backup = split_backup = None
    data_installed = split_installed = False
    try:
        build_output_data(source_data_dir, stage_data, new_splits, decisions, image_mode)
        write_splits(stage_splits, new_splits)
        duplicates = exact_duplicates(stage_data, new_splits)
        if duplicates:
            raise RuntimeError(f"Generated dataset still has {len(duplicates)} exact duplicate groups.")
        dataset_stats(stage_data, new_splits)
        data_backup = replace_generated_directory(stage_data, output_data_dir, overwrite)
        data_installed = True
        split_backup = replace_generated_directory(stage_splits, output_split_dir, overwrite)
        split_installed = True
    except Exception:
        for installed, destination, backup in (
            (split_installed, output_split_dir, split_backup),
            (data_installed, output_data_dir, data_backup),
        ):
            if not installed:
                continue
            if destination.exists():
                shutil.rmtree(destination)
            if backup is not None:
                backup.replace(destination)
        raise
    finally:
        if stage_data.exists():
            shutil.rmtree(stage_data)
        if stage_splits.exists():
            shutil.rmtree(stage_splits)
        if data_backup is not None and data_backup.exists():
            shutil.rmtree(data_backup)
        if split_backup is not None and split_backup.exists():
            shutil.rmtree(split_backup)


def main() -> None:
    args = parse_args()
    if not 0.0 < args.shape_iou_threshold <= 1.0:
        raise ValueError("--shape_iou_threshold must be in (0, 1].")
    if not 0.0 < args.shape_containment_threshold <= 1.0:
        raise ValueError("--shape_containment_threshold must be in (0, 1].")
    if args.shape_centroid_threshold < 0.0:
        raise ValueError("--shape_centroid_threshold must be non-negative.")
    if args.union_polygon_tolerance < 0.0:
        raise ValueError("--union_polygon_tolerance must be non-negative.")
    if args.tie_tolerance < 0:
        raise ValueError("--tie_tolerance must be non-negative.")
    summary_csv = resolve_path(args.summary_csv)
    details_csv = resolve_path(args.details_csv)
    data_dir = resolve_path(args.data_dir)
    split_dir = resolve_path(args.split_dir)
    output_data_dir = resolve_path(args.output_data_dir)
    output_split_dir = resolve_path(args.output_split_dir)
    log_csv = resolve_path(args.log_csv)
    if output_data_dir.resolve() == data_dir.resolve():
        raise ValueError("--output_data_dir must differ from --data_dir.")
    if output_split_dir.resolve() == split_dir.resolve():
        raise ValueError("--output_split_dir must differ from --split_dir.")
    splits = read_split_files(split_dir)
    groups = load_duplicate_groups(
        summary_csv, details_csv, data_dir, splits, args.cross_split_only
    )
    image_counts, class_counts = dataset_stats(data_dir, splits)
    shape_match_thresholds = ShapeMatchThresholds(
        iou=args.shape_iou_threshold,
        containment=args.shape_containment_threshold,
        centroid=args.shape_centroid_threshold,
    )
    decisions, projected_images, projected_classes = build_cleanup_plan(
        groups,
        data_dir,
        image_counts,
        class_counts,
        shape_match_thresholds,
        args.union_polygon_tolerance,
        args.tie_tolerance,
    )
    new_splits = projected_splits(splits, decisions)
    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN'}")
    print(f"Exact duplicate groups selected: {len(groups)}")
    print(f"Image/JSON pairs removed from generated dataset: {sum(len(d.remove) for d in decisions)}\n")
    print_plan(decisions)
    print_stats("Current statistics", image_counts, class_counts)
    print_stats("Projected merged statistics", projected_images, projected_classes)
    write_cleanup_log(log_csv, decisions, args.apply)
    print(f"\nCleanup log: {log_csv}")
    if not args.apply:
        print("Dry-run complete. Source data and split files were not modified.")
        print(f"With --apply, data will be written to: {output_data_dir}")
        print(f"With --apply, splits will be written to: {output_split_dir}")
        return
    apply_cleanup(
        data_dir,
        output_data_dir,
        output_split_dir,
        new_splits,
        decisions,
        args.image_mode,
        args.overwrite,
    )
    if exact_duplicates(output_data_dir, new_splits):
        raise RuntimeError("Verification failed: exact duplicate images remain.")
    print(f"Generated data directory: {output_data_dir}")
    print(f"Generated split directory: {output_split_dir}")
    print("Source images, source JSON files, and original split files were not modified.")
    print("Exact duplicate groups remaining in generated splits: 0")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise
