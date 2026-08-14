#!/usr/bin/env python3
"""Generate a Markdown inspection report from vision pipeline JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.report.pipeline.report_pipeline import ReportPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an LLM inspection report from detection JSON.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("pipelines/report/configs/report.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    with resolve_path(args.config).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    llm_config = config.get("llm")
    if not isinstance(llm_config, dict):
        raise ValueError("Missing 'llm' configuration section.")

    report_config = config.get("report", {})
    output_dir = resolve_path(Path(report_config.get("output_dir", "outputs/reports")))
    pipeline = ReportPipeline(llm_config, output_dir=output_dir)
    output_path = resolve_path(args.output) if args.output else None
    saved_path = pipeline.generate_and_save(resolve_path(args.input), output_path)
    print(f"Saved report to {saved_path}")


if __name__ == "__main__":
    main()
