#!/usr/bin/env python3
"""Evaluate YOLO detector and optionally export visualized bad cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.yolo.evaluator import YOLOEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO tunnel defect detector.")
    parser.add_argument("--config", type=Path, default=Path("yolo_detector/configs/predict.yaml"))
    parser.add_argument("--model", type=Path, required=True, help="YOLO weights to evaluate.")
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML to evaluate.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--project", type=Path, default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--save-badcases", action="store_true")
    parser.add_argument("--badcase-dir", type=Path, default=None)
    parser.add_argument("--badcase-conf", type=float, default=0.02)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument(
        "--pipe-confusion-only",
        action="store_true",
        help="Only report Pipe GT to Water stain prediction confusion.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluator = YOLOEvaluator(args.config, model_path=args.model)
    predict_cfg = evaluator.config.get("predict", {})
    if args.pipe_confusion_only:
        evaluator.diagnose_pipe_to_water_stain(
            data=args.data,
            split=args.split,
            confidence=args.conf if args.conf is not None else float(predict_cfg.get("conf", 0.25)),
            nms_iou=args.iou if args.iou is not None else float(predict_cfg.get("iou", 0.7)),
            match_iou=args.match_iou,
            image_size=args.imgsz if args.imgsz is not None else int(predict_cfg.get("imgsz", 1024)),
            device=args.device if args.device is not None else str(predict_cfg.get("device", "cuda:0")),
        )
        return
    overrides = {
        key: value
        for key, value in {
            "imgsz": args.imgsz,
            "device": args.device,
            "conf": args.conf,
            "iou": args.iou,
            "project": str(args.project.resolve()) if args.project is not None else None,
            "name": args.name,
            "exist_ok": args.exist_ok,
        }.items()
        if value is not None
    }
    results = evaluator.evaluate(data=args.data, split=args.split, **overrides)
    if not args.save_badcases:
        return

    save_dir = getattr(results, "save_dir", None)
    badcase_dir = args.badcase_dir or (Path(save_dir) / "badcases" if save_dir else Path("yolo_detector/outputs/eval/badcases"))
    evaluator.export_badcases(
        output_dir=badcase_dir,
        data=args.data,
        split=args.split,
        confidence=args.badcase_conf,
        nms_iou=args.iou if args.iou is not None else float(predict_cfg.get("iou", 0.7)),
        match_iou=args.match_iou,
        image_size=args.imgsz if args.imgsz is not None else int(predict_cfg.get("imgsz", 1280)),
        device=args.device if args.device is not None else str(predict_cfg.get("device", "cuda:0")),
    )


if __name__ == "__main__":
    main()
