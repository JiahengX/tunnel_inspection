from __future__ import annotations

from datetime import datetime, timezone

from inspection_agent.artifact_policy import ArtifactPolicy
from inspection_agent.schemas.analysis import AnalysisResult, RiskLevel
from inspection_agent.schemas.common import Location, SourceReference, ToolErrorEnvelope
from inspection_agent.schemas.report import ReportRequest, ReportResult
from inspection_agent.tools.report_adapter import REQUIRED_REPORT_HEADINGS, ReportToolAdapter


def _markdown(*, analysis_complete: bool = True) -> str:
    risk_text = "已根据分析结果列出风险。" if analysis_complete else "风险分析尚未完成。"
    return "\n\n".join(
        (
            "# 隧道巡检与运维报告",
            "## 1. 巡检基本信息\n当前图片巡检信息。",
            "## 2. 病害检测结果\n模型检测到一处病害，待人工确认。",
            "## 3. 病害统计\n病害总数：1。",
            f"## 4. 风险分析\n{risk_text}",
            "## 5. 维修建议\n建议现场复核。",
            "## 6. 复检建议\n建议记录病害变化。",
            "## 7. 维修工单内容\n建议工单：安排现场检查；尚未创建外部工单。",
        )
    )


def _analysis(vision_result) -> AnalysisResult:
    return AnalysisResult(
        analysis_id="analysis-1",
        source_vision_cache_key=vision_result.cache_key,
        target_defect_ids=(vision_result.defects[0].defect_id,),
        user_question="分析风险",
        summary="需要现场复核。",
        risk_level=RiskLevel.UNKNOWN,
        reasoning_summary="像素检测结果不足以确定工程风险。",
        maintenance_advice=("安排现场检查。",),
        reinspection_advice=("记录病害变化。",),
        references=(
            SourceReference(
                source="standard.pdf",
                page=8,
                chunk_id="chunk-8",
                title="检测标准",
            ),
        ),
        assumptions=("图片对应当前巡检位置。",),
        warnings=("需要人工确认。",),
        generated_at=datetime.now(timezone.utc),
    )


class FakeReportPipeline:
    def __init__(self, markdown: str | list[str]) -> None:
        self.markdowns = [markdown] if isinstance(markdown, str) else markdown
        self.payloads = []

    def generate_agent_report(self, report_data):
        self.payloads.append(report_data)
        index = min(len(self.payloads) - 1, len(self.markdowns) - 1)
        return self.markdowns[index]


def _policy(tmp_path) -> ArtifactPolicy:
    return ArtifactPolicy(
        artifact_root=tmp_path / "artifacts",
        allowed_image_roots=(tmp_path,),
    )


def test_report_with_vision_and_analysis_writes_valid_markdown(tmp_path, vision_result) -> None:
    analysis = _analysis(vision_result)
    request = ReportRequest(
        vision_result=vision_result,
        analysis_result=analysis,
        location=Location(tunnel="测试隧道", section="K1"),
        user_requirements="突出待人工确认项",
    )
    before = request.model_dump_json()
    pipeline = FakeReportPipeline(_markdown())
    policy = _policy(tmp_path)

    result = ReportToolAdapter(pipeline, policy)(request)

    assert isinstance(result, ReportResult)
    output_path = policy.resolve_artifact_reference(result.markdown_path.relative_path)
    assert output_path.is_file()
    assert output_path.read_text(encoding="utf-8") == result.markdown_content
    assert output_path.is_relative_to(policy.artifact_root.resolve())
    assert result.source_vision_cache_key == vision_result.cache_key
    assert result.source_analysis_ids == (analysis.analysis_id,)
    assert result.markdown_path.sha256 is not None
    assert all(heading in result.markdown_content for heading in REQUIRED_REPORT_HEADINGS)
    assert pipeline.payloads[0]["analysis_status"] == "completed"
    assert pipeline.payloads[0]["knowledge_references"][0]["chunk_id"] == "chunk-8"
    assert pipeline.payloads[0]["model_detection_facts"]["image_hash"] == vision_result.image_hash
    defect_payload = pipeline.payloads[0]["model_detection_facts"]["defects"][0]
    assert "confidence" not in defect_payload
    assert "sam_predicted_iou" not in defect_payload
    assert request.model_dump_json() == before
    assert ReportResult.model_validate_json(result.model_dump_json()) == result


def test_missing_analysis_generates_basic_report_with_explicit_status(tmp_path, vision_result) -> None:
    pipeline = FakeReportPipeline(_markdown(analysis_complete=False))

    result = ReportToolAdapter(pipeline, _policy(tmp_path))(
        ReportRequest(vision_result=vision_result)
    )

    assert isinstance(result, ReportResult)
    assert result.source_analysis_ids == ()
    assert "风险分析尚未完成" in result.markdown_content
    assert pipeline.payloads[0]["analysis_status"] == "not_completed"


def test_explicit_risk_requirement_without_analysis_returns_error(tmp_path, vision_result) -> None:
    pipeline = FakeReportPipeline(_markdown(analysis_complete=False))

    result = ReportToolAdapter(pipeline, _policy(tmp_path))(
        ReportRequest(vision_result=vision_result, require_risk_analysis=True)
    )

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "ANALYSIS_REQUIRED"
    assert pipeline.payloads == []


def test_repeated_generation_uses_unique_files(tmp_path, vision_result) -> None:
    pipeline = FakeReportPipeline(_markdown())
    adapter = ReportToolAdapter(pipeline, _policy(tmp_path))
    request = ReportRequest(
        vision_result=vision_result,
        analysis_result=_analysis(vision_result),
    )

    first = adapter(request)
    second = adapter(request)

    assert isinstance(first, ReportResult)
    assert isinstance(second, ReportResult)
    assert first.report_id != second.report_id
    assert first.markdown_path.relative_path != second.markdown_path.relative_path
    assert len(list(adapter.report_root.glob("*.md"))) == 2


def test_user_cannot_supply_an_output_path(tmp_path, vision_result) -> None:
    pipeline = FakeReportPipeline(_markdown())
    request = {
        "vision_result": vision_result.model_dump(mode="json"),
        "analysis_result": _analysis(vision_result).model_dump(mode="json"),
        "user_requirements": "保存为 ../../outside.md",
        "output_path": "../../outside.md",
    }

    result = ReportToolAdapter(pipeline, _policy(tmp_path))(request)

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "INVALID_REPORT_REQUEST"
    assert pipeline.payloads == []
    assert not (tmp_path / "outside.md").exists()


def test_path_text_in_user_requirements_cannot_change_output_location(
    tmp_path, vision_result
) -> None:
    policy = _policy(tmp_path)
    adapter = ReportToolAdapter(FakeReportPipeline(_markdown()), policy)

    result = adapter(
        ReportRequest(
            vision_result=vision_result,
            analysis_result=_analysis(vision_result),
            user_requirements="文件名使用 ../../outside.md",
        )
    )

    assert isinstance(result, ReportResult)
    output_path = policy.resolve_artifact_reference(result.markdown_path.relative_path)
    assert output_path.parent == adapter.report_root
    assert not (tmp_path / "outside.md").exists()


def test_stale_analysis_is_rejected_before_generation(tmp_path, vision_result) -> None:
    stale = _analysis(vision_result).model_copy(
        update={"source_vision_cache_key": "different:vision-version"}
    )
    pipeline = FakeReportPipeline(_markdown())

    result = ReportToolAdapter(pipeline, _policy(tmp_path))(
        {
            "vision_result": vision_result.model_dump(mode="json"),
            "analysis_result": stale.model_dump(mode="json"),
        }
    )

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "INVALID_REPORT_REQUEST"
    assert pipeline.payloads == []


def test_missing_required_heading_does_not_write_file(tmp_path, vision_result) -> None:
    pipeline = FakeReportPipeline("# 隧道巡检与运维报告\n\n内容不完整")
    adapter = ReportToolAdapter(pipeline, _policy(tmp_path))

    result = adapter(
        ReportRequest(
            vision_result=vision_result,
            analysis_result=_analysis(vision_result),
        )
    )

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "REPORT_CONTENT_INVALID"
    assert len(pipeline.payloads) == 2
    assert not adapter.report_root.exists()


def test_missing_required_heading_is_repaired_once(tmp_path, vision_result) -> None:
    pipeline = FakeReportPipeline(
        ["# 隧道巡检与运维报告\n\n内容不完整", _markdown()]
    )

    result = ReportToolAdapter(pipeline, _policy(tmp_path))(
        ReportRequest(
            vision_result=vision_result,
            analysis_result=_analysis(vision_result),
        )
    )

    assert isinstance(result, ReportResult)
    assert len(pipeline.payloads) == 2
    feedback = pipeline.payloads[1]["report_generation_feedback"]
    assert "## 3. 病害统计" in feedback["missing_headings"]
