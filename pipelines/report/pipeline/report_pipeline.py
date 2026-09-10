"""Generate Markdown reports from vision detection JSON."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from llm.client import OpenAICompatibleClient
from llm.formatter import format_detection_result
from llm.prompt import SYSTEM_PROMPT, build_agent_report_prompt, build_report_prompt


class ReportPipeline:
    def __init__(
        self,
        llm_config: Mapping[str, Any],
        output_dir: str | Path = "outputs/reports",
    ) -> None:
        self.client = OpenAICompatibleClient(llm_config)
        self.output_dir = Path(output_dir)

    def generate(self, detection_result: str | Path | Mapping[str, Any]) -> str:
        formatted = format_detection_result(detection_result)
        return self.client.generate(SYSTEM_PROMPT, build_report_prompt(formatted))

    def generate_agent_report(self, report_data: Mapping[str, Any]) -> str:
        """Generate a formal report from a validated Agent-owned snapshot."""

        return self.client.generate(SYSTEM_PROMPT, build_agent_report_prompt(report_data))

    def generate_and_save(
        self,
        detection_result: str | Path | Mapping[str, Any],
        output_path: str | Path | None = None,
    ) -> Path:
        formatted = format_detection_result(detection_result)
        report = self.client.generate(SYSTEM_PROMPT, build_report_prompt(formatted))
        path = Path(output_path) if output_path else self.output_dir / f"{formatted['image_id']}_report.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.rstrip() + "\n", encoding="utf-8")
        return path
