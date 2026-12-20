"""Deterministic image and query selection for pixel-level diagnostics."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from yolo_detector.dataset_config import CLASS_NAMES
from yolo_detector.scripts.analyze_mixed_router import labelme_regions
from yolo_detector.yolo.evaluator import _label_path, _read_ground_truth

REGIONS = ("Background", *CLASS_NAMES)


def stratify(paths, size, seed):
    """Greedily prioritize poorly represented class × size strata, without replacement."""
    rng = np.random.default_rng(seed)
    strata = {}
    for path in paths:
        with Image.open(path) as image:
            w, h = image.size
        tags = set()
        for box in _read_ground_truth(_label_path(path), w, h):
            left, t, r, b = box.xyxy
            scale = np.sqrt((r - left) * (b - t)) * size / max(w, h)
            bucket = "small" if scale < 32 else "medium" if scale < 96 else "large"
            tags.add(CLASS_NAMES[box.class_id] + "_" + bucket)
        strata[path] = sorted(tags or {"empty"})
    remaining = list(paths)
    rng.shuffle(remaining)
    counts = Counter()
    population = Counter(t for tags in strata.values() for t in tags)
    order = []
    while remaining:
        chosen = min(remaining, key=lambda p: min((counts[t], population[t]) for t in strata[p]))
        order.append(chosen)
        counts.update(strata[chosen])
        remaining.remove(chosen)
    return order, strata


def masks_for(frame, original_shape, mask_dir):
    path = Path(frame["path"])
    annotation = ((mask_dir / path.name) if mask_dir else path.resolve()).with_suffix(".json")
    if not annotation.is_file():
        raise FileNotFoundError(f"Missing LabelMe annotation {annotation}. Set --mask-dir.")
    labels = labelme_regions(annotation, original_shape, exclude_instances=True)
    if labels is None:
        raise ValueError(f"Expected polygon annotations: {annotation}")
    x, y, r, b = frame["valid"]
    size = len(frame["image"])
    mask = np.full((size, size), 255, np.uint8)
    mask[y:b, x:r] = cv2.resize(labels, (r - x, b - y), interpolation=cv2.INTER_NEAREST_EXACT)
    return mask


def fractions(frame, shape):
    """Area weights per feature cell. No contribution from overlap or padding."""
    cache = frame.setdefault("fractions", {})
    if shape not in cache:
        cache[shape] = np.stack(
            [
                cv2.resize((frame["mask"] == i).astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA)
                for i in range(4)
            ]
        )
    return cache[shape]


def queries(frame, h, w):
    labels = frame["mask"]
    size = len(labels)
    rows = ((np.arange(h) + 0.5) * size / h).astype(int)
    cols = ((np.arange(w) + 0.5) * size / w).astype(int)
    centers = labels[np.ix_(rows, cols)]
    rng = np.random.default_rng([frame["seed"], frame["index"], h, w])
    for i, region in enumerate(REGIONS):
        zones = [("background", centers == 0)]
        if i:
            inside = (labels == i).astype(np.uint8)
            # One Query-cell-wide inner boundary; thin defects can have no interior.
            radius = max(1, round(size / max(h, w)))
            core = cv2.erode(
                inside,
                np.ones((2 * radius + 1,) * 2, np.uint8),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )[np.ix_(rows, cols)].astype(bool)
            zones = [("interior", core), ("edge", (centers == i) & ~core)]
        for zone, eligible in zones:
            ids = np.flatnonzero(eligible)
            for idx in rng.choice(ids, min(frame["queries"], len(ids)), replace=False):
                v, u = divmod(int(idx), w)
                yield int(idx), ((u + 0.5) / w, (v + 0.5) / h), region, zone
