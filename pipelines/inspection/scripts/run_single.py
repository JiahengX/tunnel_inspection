#!/usr/bin/env python3
"""Run the complete vision-to-report inspection pipeline on one image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.inspection.pipeline.inspection_pipeline import InspectionPipeline
from pipelines.report.pipeline.report_pipeline import ReportPipeline
from pipelines.vision.scripts.run_single import build_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO, SAM, and LLM report generation on one image.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--inspection_config",
        type=Path,
        default=Path("pipelines/inspection/configs/inspection.yaml"),
    )
    parser.add_argument("--vision_config", type=Path, default=None)
    parser.add_argument("--report_config", type=Path, default=None)
    parser.add_argument("--vision_output_dir", type=Path, default=None)
    parser.add_argument("--report_output_dir", type=Path, default=None)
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


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def main() -> None:
    args = parse_args()
    inspection_config = load_yaml(resolve_path(args.inspection_config))
    outputs = inspection_config.get("outputs", {})

    args.config = args.vision_config or Path(inspection_config["vision_config"])
    args.output_dir = args.vision_output_dir or Path(outputs.get("vision", "outputs/vision"))
    vision_pipeline = build_pipeline(args)

    report_config_path = args.report_config or Path(inspection_config["report_config"])
    report_config = load_yaml(resolve_path(report_config_path))
    report_output = args.report_output_dir or Path(outputs.get("reports", "outputs/reports"))
    report_pipeline = ReportPipeline(report_config["llm"], output_dir=resolve_path(report_output))

    inspection_pipeline = InspectionPipeline(vision_pipeline, report_pipeline)
    result = inspection_pipeline.process_image(resolve_path(args.input))
    print(f"Saved detection JSON to {result['detection_json_path']}")
    print(f"Saved report to {result['report_path']}")


if __name__ == "__main__":
    main()
