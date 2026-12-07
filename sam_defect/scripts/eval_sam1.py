#!/usr/bin/env python3
"""Evaluate the original SAM1 model on Labelme tunnel defect instances."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch


DEFECT_LABELS = {"Crack", "Spalling", "Water stain"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DefectInstance:
    image_name: str
    json_name: str
    instance_id: int
    class_name: str
    polygon_points: np.ndarray
    bbox: tuple[float, float, float, float]


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SAM1 point/box baseline evaluation.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--split_file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--prompt_type", choices=("point", "box"), required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save_vis", action="store_true")
    parser.add_argument("--badcase_topk", type=int, default=50)
    parser.add_argument("--multimask_output", type=parse_bool, default=True)
    return parser.parse_args()


def import_sam() -> tuple[object, object]:
    try:
        from segment_anything import SamPredictor, sam_model_registry

        return SamPredictor, sam_model_registry
    except ImportError:
        local_sam_repo = PROJECT_ROOT / "sam1_origin"
        if local_sam_repo.exists():
            sys.path.insert(0, str(local_sam_repo))
        from segment_anything import SamPredictor, sam_model_registry

        return SamPredictor, sam_model_registry


def resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA is unavailable; falling back to CPU.", stacklevel=2)
        return "cpu"
    return device


def load_sam_predictor(checkpoint: Path, model_type: str, device: str):
    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")
    SamPredictor, sam_model_registry = import_sam()
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    sam.eval()
    return SamPredictor(sam)


def read_split(split_file: Path) -> list[str]:
    with split_file.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def find_image_path(data_dir: Path, basename: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        image_path = data_dir / f"{basename}{suffix}"
        if image_path.exists():
            return image_path
    return None


def load_annotation(json_path: Path) -> dict | None:
    try:
        with json_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        warnings.warn(f"Skip unreadable annotation {json_path}: {exc}", stacklevel=2)
        return None


def polygon_to_array(points: list[list[float]], json_path: Path) -> np.ndarray | None:
    if len(points) < 3:
        warnings.warn(f"Ignore polygon with fewer than 3 points in {json_path}", stacklevel=2)
        return None
    polygon = np.asarray(points, dtype=np.float32)
    if polygon.ndim != 2 or polygon.shape[1] != 2:
        warnings.warn(f"Ignore malformed polygon in {json_path}", stacklevel=2)
        return None
    return polygon


def polygon_bbox(polygon: np.ndarray, width: int, height: int) -> tuple[float, float, float, float]:
    x_min = float(np.clip(np.min(polygon[:, 0]), 0, width - 1))
    y_min = float(np.clip(np.min(polygon[:, 1]), 0, height - 1))
    x_max = float(np.clip(np.max(polygon[:, 0]), 0, width - 1))
    y_max = float(np.clip(np.max(polygon[:, 1]), 0, height - 1))
    return x_min, y_min, x_max, y_max


def load_instances(
    data_dir: Path,
    basename: str,
    image_name: str,
    width: int,
    height: int,
) -> list[DefectInstance]:
    json_path = data_dir / f"{basename}.json"
    if not json_path.exists():
        warnings.warn(f"Missing annotation for {basename}", stacklevel=2)
        return []

    annotation = load_annotation(json_path)
    if annotation is None:
        return []

    instances: list[DefectInstance] = []
    for shape in annotation.get("shapes", []):
        class_name = shape.get("label")
        if class_name not in DEFECT_LABELS:
            continue

        polygon = polygon_to_array(shape.get("points") or [], json_path)
        if polygon is None:
            continue

        instances.append(
            DefectInstance(
                image_name=image_name,
                json_name=json_path.name,
                instance_id=len(instances),
                class_name=class_name,
                polygon_points=polygon,
                bbox=polygon_bbox(polygon, width, height),
            )
        )
    return instances


def polygon_to_mask(polygon: np.ndarray, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    points = np.rint(polygon).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    cv2.fillPoly(mask, [points], color=1)
    return mask


def point_prompt_from_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
    point_coords = np.asarray([[x, y]], dtype=np.float32)
    point_labels = np.asarray([1], dtype=np.int32)
    return point_coords, point_labels


def best_sam_mask(
    predictor,
    instance: DefectInstance,
    gt_mask: np.ndarray,
    prompt_type: str,
    multimask_output: bool = True,
) -> tuple[np.ndarray, float]:
    if prompt_type == "point":
        point_coords, point_labels = point_prompt_from_mask(gt_mask)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=multimask_output,
        )
    else:
        masks, scores, _ = predictor.predict(
            box=np.asarray(instance.bbox, dtype=np.float32),
            multimask_output=multimask_output,
        )

    best_idx = int(np.argmax(scores))
    return masks[best_idx].astype(bool), float(scores[best_idx])


def mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    intersection = np.logical_and(pred, gt).sum(dtype=np.float64)
    union = np.logical_or(pred, gt).sum(dtype=np.float64)
    pred_sum = pred.sum(dtype=np.float64)
    gt_sum = gt.sum(dtype=np.float64)

    iou = intersection / union if union else 0.0
    dice = (2.0 * intersection) / (pred_sum + gt_sum) if pred_sum + gt_sum else 0.0
    return float(iou), float(dice)


def bbox_to_string(bbox: tuple[float, float, float, float]) -> str:
    return json.dumps([round(value, 3) for value in bbox], ensure_ascii=False)


def result_row(
    instance: DefectInstance,
    prompt_type: str,
    iou: float,
    dice: float,
    sam_score: float,
    area: int,
) -> dict[str, object]:
    return {
        "image_name": instance.image_name,
        "json_name": instance.json_name,
        "instance_id": instance.instance_id,
        "class_name": instance.class_name,
        "prompt_type": prompt_type,
        "iou": f"{iou:.6f}",
        "dice": f"{dice:.6f}",
        "sam_score": f"{sam_score:.6f}",
        "area": area,
        "bbox": bbox_to_string(instance.bbox),
    }


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def blend_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    output = image.copy()
    output[mask] = (output[mask] * (1.0 - alpha) + np.asarray(color) * alpha).astype(np.uint8)
    return output


def draw_visualization(
    image_rgb: np.ndarray,
    instance: DefectInstance,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    prompt_type: str,
    iou: float,
    output_dir: Path,
) -> None:
    vis = blend_mask(image_rgb, gt_mask.astype(bool), color=(0, 220, 60), alpha=0.38)
    vis = blend_mask(vis, pred_mask.astype(bool), color=(230, 40, 40), alpha=0.38)

    if prompt_type == "point":
        point_coords, _ = point_prompt_from_mask(gt_mask)
        x, y = point_coords[0].astype(int).tolist()
        cv2.circle(vis, (x, y), radius=6, color=(255, 230, 0), thickness=-1)
        cv2.circle(vis, (x, y), radius=7, color=(0, 0, 0), thickness=2)
    else:
        x1, y1, x2, y2 = [int(round(value)) for value in instance.bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color=(255, 230, 0), thickness=2)

    class_name = sanitize_name(instance.class_name)
    output_name = (
        f"{Path(instance.image_name).stem}_inst{instance.instance_id}_"
        f"{class_name}_iou{iou:.3f}.png"
    )
    output_path = output_dir / output_name
    cv2.imwrite(str(output_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = (
        "image_name",
        "json_name",
        "instance_id",
        "class_name",
        "prompt_type",
        "iou",
        "dice",
        "sam_score",
        "area",
        "bbox",
    )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.output_dir / "visualizations"
    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    predictor = load_sam_predictor(args.checkpoint, args.model_type, device)
    rows: list[dict[str, object]] = []

    for basename in read_split(args.split_file):
        image_path = find_image_path(args.data_dir, basename)
        if image_path is None:
            warnings.warn(f"Missing image for split entry {basename}", stacklevel=2)
            continue

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            warnings.warn(f"Failed to read image {image_path}", stacklevel=2)
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]
        instances = load_instances(args.data_dir, basename, image_path.name, width, height)
        if not instances:
            continue

        predictor.set_image(image_rgb)
        for instance in instances:
            gt_mask = polygon_to_mask(instance.polygon_points, height, width)
            area = int(gt_mask.sum())
            if area == 0:
                warnings.warn(
                    f"Skip empty GT mask: {instance.json_name} instance {instance.instance_id}",
                    stacklevel=2,
                )
                continue

            pred_mask, sam_score = best_sam_mask(
                predictor,
                instance,
                gt_mask,
                args.prompt_type,
                multimask_output=args.multimask_output,
            )
            iou, dice = mask_metrics(pred_mask, gt_mask)
            rows.append(result_row(instance, args.prompt_type, iou, dice, sam_score, area))

            if args.save_vis:
                draw_visualization(
                    image_rgb=image_rgb,
                    instance=instance,
                    gt_mask=gt_mask,
                    pred_mask=pred_mask,
                    prompt_type=args.prompt_type,
                    iou=iou,
                    output_dir=vis_dir,
                )

    write_csv(args.output_dir / "results.csv", rows)
    badcases = sorted(rows, key=lambda row: float(row["iou"]))[: args.badcase_topk]
    write_csv(args.output_dir / "badcases.csv", badcases)


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
