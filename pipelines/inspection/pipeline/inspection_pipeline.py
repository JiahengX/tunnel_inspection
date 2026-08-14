"""End-to-end vision and LLM report pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pipelines.report.pipeline.report_pipeline import ReportPipeline
from pipelines.vision.pipeline.vision_pipeline import VisionPipeline
from pipelines.vision.utils.visualization import result_to_json


class InspectionPipeline:
    def __init__(self, vision_pipeline: VisionPipeline, report_pipeline: ReportPipeline) -> None:
        self.vision_pipeline = vision_pipeline
        self.report_pipeline = report_pipeline

    def process_image(self, image_path: str | Path) -> dict[str, Any]:
        vision_result = self.vision_pipeline.process_image(image_path)
        detection_result = result_to_json(vision_result)
        report_path = self.report_pipeline.generate_and_save(detection_result)
        json_path = None
        if self.vision_pipeline.save_json:
            json_path = self.vision_pipeline.output_dir / "json" / f"{vision_result.image_id}.json"
        return {
            "detection_result": detection_result,
            "detection_json_path": json_path,
            "report_path": report_path,
        }
