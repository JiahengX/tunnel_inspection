#!/usr/bin/env python3
"""Evaluate a fine-tuned image encoder together with a fine-tuned decoder."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch


def find_project_root(script_path: Path) -> Path:
    for parent in script_path.resolve().parents:
        if (parent / "sam_defect").is_dir() and (parent / "sam1_origin").is_dir():
            return parent
    raise RuntimeError("Unable to locate the project root containing sam_defect and sam1_origin.")


PROJECT_ROOT = find_project_root(Path(__file__))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "sam1_origin") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "sam1_origin"))

from sam_defect.scripts.eval_sam1 import (
    DefectInstance,
    draw_visualization,
    find_image_path,
    load_instances,
    load_sam_predictor,
    point_prompt_from_mask,
    polygon_to_mask,
    read_split,
    resolve_device,
)
from sam_defect.decoder_ft.modules.adapter.adapter_utils import attach_adapters, parse_adapter_layers
from sam_defect.decoder_ft.modules.checkpoint import load_adapter_checkpoint
from sam_defect.decoder_ft.modules.metrics import binary_metrics_from_masks
from sam_defect.encoder_ft.modules.checkpoint import load_encoder_ft_checkpoint


FIELDNAMES = (
    "image_name",
    "json_name",
    "instance_id",
    "class_name",
    "prompt_type",
    "iou",
    "dice",
    "precision",
    "recall",
    "sam_score",
    "area",
    "bbox",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned SAM1 encoder + decoder.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--split_file", type=Path, default=Path("data/archive/splits/val.txt"))
    parser.add_argument("--sam_checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--encoder_checkpoint", "--encoder", dest="encoder_checkpoint", type=Path, required=True)
    parser.add_argument(
        "--adapter_checkpoint",
        "--decoder_checkpoint",
        "--decoder",
        dest="adapter_checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--prompt_type", choices=("point", "box"), required=True)
    parser.add_argument("--adapter_position", choices=("mlp", "block_end"), default=None)
    parser.add_argument("--adapter_layers", default=None)
    parser.add_argument("--adapter_bottleneck_dim", type=int, default=None)
    parser.add_argument("--train_target", choices=("adapter", "output_head"), default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save_vis", action="store_true")
    parser.add_argument("--badcase_topk", type=int, default=50)
    return parser.parse_args()


def decoder_metadata(path: Path, device: str) -> dict:
    checkpoint = torch.load(path, map_location=device)
    return checkpoint if isinstance(checkpoint, dict) else {}


def bbox_to_string(bbox: tuple[float, float, float, float]) -> str:
    return json.dumps([round(value, 3) for value in bbox], ensure_ascii=False)


def result_row(
    instance: DefectInstance,
    prompt_type: str,
    metrics: dict[str, float],
    sam_score: float,
    area: int,
) -> dict[str, object]:
    return {
        "image_name": instance.image_name,
        "json_name": instance.json_name,
        "instance_id": instance.instance_id,
        "class_name": instance.class_name,
        "prompt_type": prompt_type,
        "iou": f"{metrics['iou']:.6f}",
        "dice": f"{metrics['dice']:.6f}",
        "precision": f"{metrics['precision']:.6f}",
        "recall": f"{metrics['recall']:.6f}",
        "sam_score": f"{sam_score:.6f}",
        "area": area,
        "bbox": bbox_to_string(instance.bbox),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def single_sam_mask(
    predictor,
    instance: DefectInstance,
    gt_mask: np.ndarray,
    prompt_type: str,
) -> tuple[np.ndarray, float]:
    if prompt_type == "point":
        point_coords, point_labels = point_prompt_from_mask(gt_mask)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=False,
        )
    else:
        masks, scores, _ = predictor.predict(
            box=np.asarray(instance.bbox, dtype=np.float32),
            multimask_output=False,
        )
    return masks[0].astype(bool), float(scores[0])


def load_fine_tuned_predictor(args: argparse.Namespace):
    device = resolve_device(args.device)
    metadata = decoder_metadata(args.adapter_checkpoint, device)
    train_target = args.train_target or metadata.get("train_target", "adapter")

    predictor = load_sam_predictor(args.sam_checkpoint, args.model_type, device)
    if train_target == "adapter":
        attach_adapters(
            predictor.model.mask_decoder,
            adapter_position=args.adapter_position or metadata.get("adapter_position", "mlp"),
            bottleneck_dim=args.adapter_bottleneck_dim or int(metadata.get("adapter_bottleneck_dim", 64)),
            layer_indices=parse_adapter_layers(args.adapter_layers or metadata.get("adapter_layers")),
        )

    predictor.model.to(device=device)
    load_encoder_ft_checkpoint(args.encoder_checkpoint, predictor.model, device)
    load_adapter_checkpoint(args.adapter_checkpoint, predictor.model.mask_decoder, device)
    predictor.model.eval()
    return predictor


def evaluate(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.output_dir / "visualizations"
    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    predictor = load_fine_tuned_predictor(args)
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

            pred_mask, sam_score = single_sam_mask(predictor, instance, gt_mask, args.prompt_type)
            metrics = binary_metrics_from_masks(pred_mask, gt_mask)
            rows.append(result_row(instance, args.prompt_type, metrics, sam_score, area))

            if args.save_vis:
                draw_visualization(
                    image_rgb=image_rgb,
                    instance=instance,
                    gt_mask=gt_mask,
                    pred_mask=pred_mask,
                    prompt_type=args.prompt_type,
                    iou=metrics["iou"],
                    output_dir=vis_dir,
                )

    write_csv(args.output_dir / "results.csv", rows)
    badcases = sorted(rows, key=lambda row: float(row["iou"]))[: args.badcase_topk]
    write_csv(args.output_dir / "badcases.csv", badcases)


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
