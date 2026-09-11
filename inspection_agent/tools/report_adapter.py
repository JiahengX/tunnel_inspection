"""Safe formal-report adapter over the existing ReportPipeline."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol
from uuid import uuid4

from pydantic import ValidationError

from inspection_agent.artifact_policy import ArtifactPolicy
from inspection_agent.schemas.common import ArtifactReference, ToolError, ToolErrorEnvelope
from inspection_agent.schemas.report import ReportRequest, ReportResult


REQUIRED_REPORT_HEADINGS = (
    "# 隧道巡检与运维报告",
    "## 1. 巡检基本信息",
    "## 2. 病害检测结果",
    "## 3. 病害统计",
    "## 4. 风险分析",
    "## 5. 维修建议",
    "## 6. 复检建议",
    "## 7. 维修工单内容",
)


class AgentReportPipeline(Protocol):
    def generate_agent_report(self, report_data: Mapping[str, Any]) -> str: ...


class ReportToolAdapter:
    """Generate and exclusively save one versioned Markdown report."""

    def __init__(
        self,
        pipeline: AgentReportPipeline,
        artifact_policy: ArtifactPolicy,
        *,
        reports_directory: str = "reports",
    ) -> None:
        self.pipeline = pipeline
        self.artifact_policy = artifact_policy
        report_root = artifact_policy.resolve_artifact_reference(reports_directory)
        artifact_root = artifact_policy.artifact_root.expanduser().resolve()
        if not report_root.is_relative_to(artifact_root):
            raise ValueError("Report output directory must be inside artifact_root.")
        self.report_root = report_root
        self.reports_directory = report_root.relative_to(artifact_root).as_posix()

    def __call__(self, request: ReportRequest | dict[str, Any]) -> ReportResult | ToolErrorEnvelope:
        try:
            request = ReportRequest.model_validate(request)
        except ValidationError as exc:
            return _error("INVALID_REPORT_REQUEST", str(exc))

        if request.require_risk_analysis and request.analysis_result is None:
            return _error(
                "ANALYSIS_REQUIRED",
                "Risk analysis was explicitly requested but AnalysisResult is missing.",
            )

        payload = _build_report_payload(request)
        try:
            markdown = self.pipeline.generate_agent_report(payload).strip()
        except Exception as exc:
            return _error("REPORT_GENERATION_FAILED", str(exc), retryable=True)

        missing = [heading for heading in REQUIRED_REPORT_HEADINGS if heading not in markdown]
        if missing:
            repair_payload = dict(payload)
            repair_payload["report_generation_feedback"] = {
                "instruction": "上一次输出缺少必需章节，请重新生成一份从标题到第 7 节都完整的报告。",
                "missing_headings": missing,
            }
            try:
                markdown = self.pipeline.generate_agent_report(repair_payload).strip()
            except Exception as exc:
                return _error("REPORT_GENERATION_FAILED", str(exc), retryable=True)
            missing = [
                heading for heading in REQUIRED_REPORT_HEADINGS if heading not in markdown
            ]
        if missing:
            return _error(
                "REPORT_CONTENT_INVALID",
                f"Generated Markdown is missing required headings: {missing}",
            )
        if request.analysis_result is None and "尚未完成" not in markdown:
            return _error(
                "REPORT_CONTENT_INVALID",
                "A basic report must state that risk analysis is not completed.",
            )

        report_id = f"report-{uuid4().hex}"
        markdown_content = markdown
        relative_path = f"{self.reports_directory}/{report_id}.md"
        output_path = self.artifact_policy.resolve_artifact_reference(relative_path)
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("x", encoding="utf-8") as report_file:
                report_file.write(markdown_content)
        except OSError as exc:
            return _error("REPORT_WRITE_FAILED", str(exc), retryable=True)

        content_hash = hashlib.sha256(markdown_content.encode("utf-8")).hexdigest()
        analysis_ids = (
            ()
            if request.analysis_result is None
            else (request.analysis_result.analysis_id,)
        )
        return ReportResult(
            report_id=report_id,
            markdown_path=ArtifactReference(
                artifact_id=report_id,
                relative_path=relative_path,
                media_type="text/markdown",
                sha256=content_hash,
            ),
            markdown_content=markdown_content,
            source_vision_cache_key=request.vision_result.cache_key,
            source_analysis_ids=analysis_ids,
            generated_at=datetime.now(timezone.utc),
        )


def _build_report_payload(request: ReportRequest) -> dict[str, Any]:
    vision = request.vision_result
    analysis = request.analysis_result
    detection_facts = {
        "image_id": vision.image_id,
        "image_hash": vision.image_hash,
        "pipeline_fingerprint": vision.metadata.pipeline_fingerprint,
        "image_shape": vision.metadata.image_shape,
        "defects": [
            defect.model_dump(
                mode="json",
                exclude={"confidence", "sam_predicted_iou"},
            )
            for defect in vision.defects
        ],
        "statistics": vision.statistics.model_dump(mode="json"),
        "quality_warnings": list(vision.warnings),
    }
    knowledge_references = (
        []
        if analysis is None
        else [reference.model_dump(mode="json") for reference in analysis.references]
    )
    analysis_inference = None if analysis is None else analysis.model_dump(mode="json")
    manual_confirmation = list(vision.warnings)
    if analysis is None:
        manual_confirmation.append("风险分析尚未完成，需要先运行 Analysis Tool 或由专业人员复核。")
    else:
        manual_confirmation.extend(analysis.warnings)
        manual_confirmation.extend(analysis.assumptions)

    return {
        "inspection": {
            "location": None
            if request.location is None
            else request.location.model_dump(mode="json"),
            "user_requirements": request.user_requirements,
        },
        "model_detection_facts": detection_facts,
        "analysis_status": "not_completed" if analysis is None else "completed",
        "knowledge_references": knowledge_references,
        "analysis_inference": analysis_inference,
        "items_requiring_manual_confirmation": list(dict.fromkeys(manual_confirmation)),
    }


def _error(
    code: str,
    message: str,
    *,
    retryable: bool = False,
) -> ToolErrorEnvelope:
    return ToolErrorEnvelope(
        error=ToolError(
            code=code,
            message=(message or code)[:2048],
            retryable=retryable,
        )
    )
