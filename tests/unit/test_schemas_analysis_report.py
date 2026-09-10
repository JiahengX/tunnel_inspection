from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult, RiskLevel
from inspection_agent.schemas.common import ArtifactReference, Location, SourceReference
from inspection_agent.schemas.report import ReportRequest, ReportResult
from inspection_agent.schemas.vision import VisionResult


def make_analysis(vision_result: VisionResult) -> AnalysisResult:
    return AnalysisResult(
        analysis_id="analysis-1",
        source_vision_cache_key=vision_result.cache_key,
        target_defect_ids=("defect-001",),
        user_question="这个裂缝严重吗？",
        summary="当前证据不足以给出确定的工程风险结论。",
        risk_level=RiskLevel.UNKNOWN,
        reasoning_summary="视觉结果提供了像素位置，但缺少标定和现场信息。",
        maintenance_advice=("安排人工现场复核。",),
        reinspection_advice=("记录复检图像和位置。",),
        references=(
            SourceReference(source="inspection-standard.pdf", page=12, chunk_id="chunk-12"),
        ),
        assumptions=("输入图像对应当前巡检位置。",),
        warnings=("不能从检测置信度直接推导工程风险。",),
        generated_at=datetime.now(timezone.utc),
    )


def test_analysis_request_validates_target_defects(vision_result: VisionResult) -> None:
    request = AnalysisRequest(
        vision_result=vision_result,
        user_question="分析当前裂缝",
        target_defect_ids=("defect-001",),
        location=Location(tunnel="示例隧道", section="K1"),
    )
    assert request.target_defect_ids == ("defect-001",)

    with pytest.raises(ValidationError, match="not present"):
        AnalysisRequest(
            vision_result=vision_result,
            user_question="分析不存在的病害",
            target_defect_ids=("defect-999",),
        )


def test_analysis_result_json_round_trip_and_risk_validation(vision_result: VisionResult) -> None:
    result = make_analysis(vision_result)

    assert AnalysisResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        AnalysisResult.model_validate({**result.model_dump(), "risk_level": "certainly-dangerous"})


def test_report_contract_round_trip(vision_result: VisionResult) -> None:
    analysis = make_analysis(vision_result)
    request = ReportRequest(vision_result=vision_result, analysis_result=analysis)
    result = ReportResult(
        report_id="report-1",
        markdown_path=ArtifactReference(
            artifact_id="report-1",
            relative_path="reports/report-1.md",
            media_type="text/markdown",
        ),
        markdown_content="# 隧道巡检报告\n",
        source_vision_cache_key=vision_result.cache_key,
        source_analysis_ids=(analysis.analysis_id,),
        generated_at=datetime.now(timezone.utc),
    )

    assert request.schema_version == "1.0"
    assert ReportResult.model_validate_json(result.model_dump_json()) == result


def test_report_request_can_explicitly_require_risk_analysis(vision_result: VisionResult) -> None:
    request = ReportRequest(
        vision_result=vision_result,
        require_risk_analysis=True,
    )

    assert request.require_risk_analysis is True


def test_report_request_rejects_stale_analysis(vision_result: VisionResult) -> None:
    stale = make_analysis(vision_result).model_copy(update={"source_vision_cache_key": "stale:key"})

    with pytest.raises(ValidationError, match="not derived"):
        ReportRequest(vision_result=vision_result, analysis_result=stale)
