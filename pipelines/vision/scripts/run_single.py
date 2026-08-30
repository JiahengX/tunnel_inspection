#!/usr/bin/env python3
"""Run synchronous YOLO + SAM inference on one image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.vision.models.sam_segmenter import SAMSegmenter
from pipelines.vision.models.yolo_wrapper import YOLOWrapper
from pipelines.vision.pipeline.vision_pipeline import VisionPipeline


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synchronous YOLO + SAM inference on one image.")
    parser.add_argument("--config", type=Path, default=Path("pipelines/vision/configs/pipeline.yaml"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/vision/sync"))
    parser.add_argument("--yolo_weights", type=Path, default=None)
    parser.add_argument("--sam_checkpoint", type=Path, default=None)
    parser.add_argument("--encoder_checkpoint", type=Path, default=None)
    parser.add_argument("--adapter_checkpoint", type=Path, default=None)
    parser.add_argument("--adapter_position", choices=("mlp", "block_end"), default=None)
    parser.add_argument("--adapter_layers", default=None)
    parser.add_argument("--adapter_bottleneck_dim", type=int, default=None)
    parser.add_argument("--train_target", choices=("adapter", "output_head"), default=None)
    parser.add_argument("--yolo_device", default=None)
    parser.add_argument("--sam_device", default=None)
    return parser.parse_args()


def build_pipeline(args: argparse.Namespace) -> VisionPipeline:
    cfg = load_config(resolve_path(args.config))
    yolo_cfg = cfg["yolo"]
    sam_cfg = cfg["sam"]
    box_cfg = cfg.get("box_postprocess", {})
    merge_cfg = cfg.get("box_merge", {})
    pipe_cfg = cfg.get("pipeline", {})

    detector = YOLOWrapper(
        weights_path=resolve_path(args.yolo_weights or yolo_cfg["weights"]),
        device=args.yolo_device or yolo_cfg.get("device", "cuda:0"),
        conf_threshold=float(yolo_cfg.get("conf_threshold", 0.25)),
        iou_threshold=float(yolo_cfg.get("iou_threshold", 0.7)),
        image_size=int(yolo_cfg.get("image_size", 1024)),
        min_box_size=float(box_cfg.get("min_box_size", 2)),
    )
    segmenter = SAMSegmenter(
        model_type=sam_cfg.get("model_type", "vit_b"),
        checkpoint_path=resolve_path(args.sam_checkpoint or sam_cfg["checkpoint"]),
        encoder_checkpoint_path=resolve_path(
            args.encoder_checkpoint or sam_cfg["encoder_checkpoint"]
        )
        if args.encoder_checkpoint or sam_cfg.get("encoder_checkpoint")
        else None,
        adapter_checkpoint_path=resolve_path(
            args.adapter_checkpoint or sam_cfg["adapter_checkpoint"]
        )
        if args.adapter_checkpoint or sam_cfg.get("adapter_checkpoint")
        else None,
        adapter_position=args.adapter_position or sam_cfg.get("adapter_position"),
        adapter_layers=args.adapter_layers or sam_cfg.get("adapter_layers"),
        adapter_bottleneck_dim=args.adapter_bottleneck_dim
        or sam_cfg.get("adapter_bottleneck_dim"),
        train_target=args.train_target or sam_cfg.get("train_target"),
        device=args.sam_device or sam_cfg.get("device", "cuda:0"),
        multimask_output=bool(sam_cfg.get("multimask_output", False)),
    )
    return VisionPipeline(
        detector=detector,
        segmenter=segmenter,
        output_dir=resolve_path(args.output_dir),
        padding_ratio=float(box_cfg.get("padding_ratio", 0.05)),
        min_padding_pixels=float(box_cfg.get("min_padding_pixels", 4)),
        min_box_size=float(box_cfg.get("min_box_size", 2)),
        box_merge_enabled=bool(merge_cfg.get("enabled", True)),
        box_merge_containment_threshold=float(merge_cfg.get("containment_threshold", 0.95)),
        box_merge_iou_threshold=float(merge_cfg.get("iou_threshold", 0.85)),
        save_masks=bool(pipe_cfg.get("save_masks", True)),
        save_visualizations=bool(pipe_cfg.get("save_visualizations", True)),
        save_json=bool(pipe_cfg.get("save_json", True)),
    )


def main() -> None:
    args = parse_args()
    pipeline = build_pipeline(args)
    result = pipeline.process_image(resolve_path(args.input))
    pipeline.write_summary([result])
    print(f"Saved YOLO + SAM result to {resolve_path(args.output_dir)}")


if __name__ == "__main__":
    main()
