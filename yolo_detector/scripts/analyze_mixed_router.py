#!/usr/bin/env python3
"""Measure spatial routing by original-image region on a held-out split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo_detector.dataset_config import AUGMENTED_DATA_YAML, CLASS_NAMES, SOURCE_DATA_DIR
from yolo_detector.yolo.evaluator import _dataset_split, _label_path, resolve_project_path
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.router_stats import RouterStats
from yolo_detector.yolo.yolo.sfs import ROUTER_TYPES, ResidualDynamicMixedSFS

EXPERIMENT = "p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual"
REGIONS = ("Background", *CLASS_NAMES)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(f"outputs/yolo/runs/{EXPERIMENT}/weights/best.pt"))
    parser.add_argument("--data", type=Path, default=AUGMENTED_DATA_YAML)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mask-dir", type=Path, help="Original-size <stem>.png class maps or LabelMe JSON.")
    parser.add_argument("--output-root", type=Path, default=Path(f"outputs/yolo/analysis/{EXPERIMENT}"))
    parser.add_argument("--visual-limit", type=int, default=20, help="Save visualizations for the first N images.")
    args = parser.parse_args(argv)
    if args.imgsz <= 0 or args.imgsz % 32 or args.visual_limit < 0:
        parser.error("imgsz must be a positive multiple of 32 and visual-limit must be nonnegative")
    return args


def labelme_regions(annotation, shape, *, exclude_instances=False):
    """Rasterize original LabelMe polygons. 255 marks ambiguous pixels."""
    data = json.loads(annotation.read_text(encoding="utf-8"))
    shapes = [item for item in data["shapes"] if item["label"] in CLASS_NAMES]
    if not all(item.get("shape_type", "polygon") == "polygon" for item in shapes):
        return None
    if (data["imageHeight"], data["imageWidth"]) != shape:
        raise ValueError(f"Annotation resolution mismatch: {annotation}")
    labels = np.zeros(shape, dtype=np.uint8)
    plane = np.zeros_like(labels)
    for item in shapes:
        points = np.rint(item["points"]).astype(np.int32)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(f"Invalid polygon: {annotation}")
        category = CLASS_NAMES.index(item["label"]) + 1
        plane.fill(0)
        cv2.fillPoly(plane, [points], 1)
        hit = plane.astype(bool)
        conflict = hit & (labels != 0)
        if not exclude_instances:
            conflict &= labels != category
        labels[hit] = category
        labels[conflict] = 255
    return labels


def region_map(image_path, shape, mask_dir=None, source_dir=None):
    """IDs 1..3 are foreground, 0 background, 255 ignored/cross-class overlap."""
    height, width = shape
    if mask_dir:
        png = mask_dir / (image_path.stem + ".png")
        if png.is_file():
            from PIL import Image
            with Image.open(png) as image:
                labels = np.asarray(image)
            if labels.shape != shape or not np.isin(labels, [0, 1, 2, 3, 255]).all():
                raise ValueError(f"{png}: expected original-size class IDs 0,1,2,3,255")
            return labels, "mask_png"

    masks = np.zeros((3, height, width), dtype=np.uint8)
    directories = (mask_dir, image_path.resolve().parent, source_dir)
    for directory in directories:
        if directory is None:
            continue
        annotation = directory / (image_path.stem + ".json")
        if not annotation.is_file():
            continue
        regions = labelme_regions(annotation, shape)
        if regions is not None:
            return regions, "labelme_polygon"

    label = _label_path(image_path)
    sources = set()
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        category, *coords = line.split()
        index = int(category)
        values = np.asarray(coords, dtype=float)
        if index not in range(3) or not np.isfinite(values).all():
            raise ValueError(f"Invalid annotation: {label}")
        if len(values) == 4:
            x, y, w, h = values
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid box: {label}")
            left, top = np.floor([(x - w / 2) * width, (y - h / 2) * height]).astype(int)
            right, bottom = np.ceil([(x + w / 2) * width, (y + h / 2) * height]).astype(int)
            masks[index, max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)] = 1
            sources.add("gt_box_approximation")
        elif len(values) >= 6 and len(values) % 2 == 0:
            points = np.rint(values.reshape(-1, 2) * [width, height]).astype(np.int32)
            cv2.fillPoly(masks[index], [points], 1)
            sources.add("yolo_polygon")
        else:
            raise ValueError(f"Invalid YOLO label: {label}")
    return exclusive_regions(masks), "+".join(sorted(sources)) or "empty_label"


def exclusive_regions(masks):
    labels = np.zeros_like(masks[0])
    for index, mask in enumerate(masks, 1):
        labels[mask != 0] = index
    labels[masks.sum(axis=0, dtype=np.uint8) > 1] = 255
    return labels


def restore_gates(gates, shape, size):
    """Invert centered LetterBox using pixel centers, excluding padded P2 cells."""
    height, width = shape
    ratio = size / max(shape)
    axes = []
    for length, cells in ((width, gates.shape[1]), (height, gates.shape[0])):
        resized = round(length * ratio)
        pad = round((size - resized) / 2 - 0.1)
        positions = (np.arange(length, dtype=np.float32) + 0.5) * resized / length + pad
        grid = positions * cells / size - 0.5
        centers = (np.arange(cells) + 0.5) * size / cells
        valid = np.flatnonzero((centers >= pad) & (centers < pad + resized))
        if not valid.size:
            raise ValueError("No unpadded P2 center along this axis. Increase --imgsz.")
        axes.append(grid.clip(valid[0], valid[-1]).astype(np.float32))
    x, y = np.meshgrid(*axes)
    return cv2.remap(gates, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def visualize(output, image, gates):
    for index, name in enumerate(("snake", "spiral")):
        heat = cv2.applyColorMap(np.rint(gates[..., index] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        overlay = cv2.addWeighted(image, 0.55, heat, 0.45, 0)
        for suffix, frame in (("heatmap", heat), ("overlay", overlay)):
            path = output / f"{name}_{suffix}.png"
            if not cv2.imwrite(str(path), frame):
                raise OSError(f"Could not write {path}")


@torch.inference_mode()
def analyze(args):
    model_path = resolve_project_path(args.model)
    data = resolve_project_path(args.data)
    paths, names = _dataset_split(data, args.split)
    if not paths or names != dict(enumerate(CLASS_NAMES)):
        raise ValueError(f"Expected nonempty {args.split} with classes {CLASS_NAMES}")
    masks = resolve_project_path(args.mask_dir) if args.mask_dir else None
    if masks and not masks.is_dir():
        raise FileNotFoundError(masks)
    source = resolve_project_path(SOURCE_DATA_DIR)
    source_dir = source if data.resolve() == resolve_project_path(AUGMENTED_DATA_YAML).resolve() else None
    model = load_yolo(model_path).model.to(args.device).float().eval()
    router, = [layer for layer in model.modules() if isinstance(layer, ROUTER_TYPES)]
    residual = next((layer for layer in model.modules() if isinstance(layer, ResidualDynamicMixedSFS)), None)
    resize = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False, center=True)
    output = resolve_project_path(args.output_root) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output.mkdir(parents=True, exist_ok=False)
    totals = [RouterStats() for _ in REGIONS]
    sources = Counter()
    ignored = 0
    captured = []
    fields = ("region", "pixels", *RouterStats.fields)
    with router.register_forward_hook(lambda module, inputs, gates: captured.append(gates)), (
        output / "router_per_image.csv"
    ).open("w", newline="", encoding="utf-8") as stream:
        rows = csv.DictWriter(stream, fieldnames=("image", "source", "ignored_pixels", *fields))
        rows.writeheader()
        for i, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                raise OSError(f"Could not read {path}")
            shape = image.shape[:2]
            regions, source = region_map(path, shape, masks, source_dir)
            sources[source] += 1
            excluded = int((regions == 255).sum())
            ignored += excluded
            rgb = cv2.cvtColor(resize(image=image), cv2.COLOR_BGR2RGB)
            model(torch.from_numpy(rgb).permute(2, 0, 1)[None].to(args.device).float() / 255)
            gates = captured.pop()[0].permute(1, 2, 0).cpu().numpy()
            if not np.isfinite(gates).all():
                raise ValueError(f"Non-finite router output for {path}")
            restored = restore_gates(gates, shape, args.imgsz)
            for index, name in enumerate(REGIONS):
                local = RouterStats()
                local.update(torch.from_numpy(restored[regions == index]))
                totals[index].merge(local)
                rows.writerow(dict(image=str(path), source=source, ignored_pixels=excluded,
                                   region=name, pixels=local.count, **local.result()))
            if i < args.visual_limit:
                directory = output / f"{i:05d}_{path.stem}"
                directory.mkdir()
                visualize(directory, image, restored)

    with (output / "router_regions.csv").open("w", newline="", encoding="utf-8") as stream:
        rows = csv.DictWriter(stream, fieldnames=fields)
        rows.writeheader()
        for name, stats in zip(REGIONS, totals, strict=True):
            rows.writerow(dict(region=name, pixels=stats.count, **stats.result()))
    settings = {
        "alpha": float(residual.alpha) if residual is not None else None,
        "sampling_module": type(residual.snake_sfs).__name__ if residual is not None else None,
        **vars(args), "model": model_path, "data": data, "images": len(paths), "sources": sources,
        "mask_dir": masks, "source_dir": source_dir,
        "ignored_pixels": ignored, "regions": REGIONS, "overlap": "same-class union, cross-class excluded",
        "statistics": "pixel-weighted, original resolution, bilinear inverse LetterBox, population std",
        "heatmaps": "viridis 0..1", "entropy": "mean per-pixel entropy in nats",
    }
    (output / "settings.json").write_text(json.dumps(settings, default=str, indent=2), encoding="utf-8")
    print(f"{len(paths)} images, region sources {dict(sources)}, results in {output}")
    return output


if __name__ == "__main__":
    analyze(parse_args())
