#!/usr/bin/env python3
"""Evaluate YOLO after applying the Vision Pipeline box merge."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.yolo.evaluator import load_yaml, resolve_project_path
from yolo_detector.yolo.pipeline_evaluator import PipelineYOLOEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO with Vision Pipeline box merging.")
    parser.add_argument("--config", type=Path, default=Path("yolo_detector/configs/predict.yaml"))
    parser.add_argument(
        "--pipeline-config",
        type=Path,
        default=Path("pipelines/vision/configs/pipeline.yaml"),
        help="Vision Pipeline config used for YOLO and box-merge defaults.",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None, help="Ultralytics native NMS IoU threshold.")
    parser.add_argument("--project", type=Path, default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--merge-containment-iou", type=float, default=None)
    parser.add_argument("--merge-box-iou", type=float, default=None)
    parser.add_argument("--save-badcases", action="store_true")
    parser.add_argument("--badcase-dir", type=Path, default=None)
    parser.add_argument("--badcase-conf", type=float, default=None)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument(
        "--pipe-confusion-only",
        action="store_true",
        help="Only report Pipe GT to Water stain prediction confusion after pipeline box merge.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_config = load_yaml(resolve_project_path(args.pipeline_config))
    yolo_config = pipeline_config.get("yolo", {})
    merge_config = pipeline_config.get("box_merge", {})
    evaluator = PipelineYOLOEvaluator(args.config, model_path=args.model)
    image_size = args.imgsz if args.imgsz is not None else int(yolo_config.get("image_size", 1280))
    device = args.device if args.device is not None else str(yolo_config.get("device", "cuda:0"))
    confidence = args.conf if args.conf is not None else float(yolo_config.get("conf_threshold", 0.02))
    nms_iou = args.iou if args.iou is not None else float(yolo_config.get("iou_threshold", 0.7))
    containment_threshold = (
        args.merge_containment_iou
        if args.merge_containment_iou is not None
        else float(merge_config.get("containment_threshold", 0.95))
    )
    merge_iou_threshold = (
        args.merge_box_iou
        if args.merge_box_iou is not None
        else float(merge_config.get("iou_threshold", 0.85))
    )
    if args.pipe_confusion_only:
        evaluator.diagnose_pipe_to_water_stain_pipeline(
            data=args.data,
            split=args.split,
            confidence=confidence,
            nms_iou=nms_iou,
            match_iou=args.match_iou,
            image_size=image_size,
            device=device,
            containment_threshold=containment_threshold,
            merge_iou_threshold=merge_iou_threshold,
        )
        return
    overrides = {
        key: value
        for key, value in {
            "imgsz": image_size,
            "device": device,
            "conf": confidence,
            "iou": nms_iou,
            "project": str(args.project.resolve()) if args.project is not None else None,
            "name": args.name,
            "exist_ok": args.exist_ok,
        }.items()
        if value is not None
    }
    results = evaluator.evaluate_pipeline(
        data=args.data,
        split=args.split,
        containment_threshold=containment_threshold,
        merge_iou_threshold=merge_iou_threshold,
        **overrides,
    )
    if not args.save_badcases:
        return

    save_dir = getattr(results, "save_dir", None)
    badcase_dir = args.badcase_dir or (
        Path(save_dir) / "badcases" if save_dir else Path("yolo_detector/outputs/eval_pipeline/badcases")
    )
    evaluator.export_pipeline_badcases(
        output_dir=badcase_dir,
        data=args.data,
        split=args.split,
        confidence=args.badcase_conf if args.badcase_conf is not None else confidence,
        nms_iou=nms_iou,
        match_iou=args.match_iou,
        image_size=image_size,
        device=device,
        containment_threshold=containment_threshold,
        merge_iou_threshold=merge_iou_threshold,
    )


if __name__ == "__main__":
    main()
