from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from mcp import Client

from inspection_agent.agent import (
    AgentRuntime,
    AgentToolCall,
    AgentTurn,
    InspectionAgent,
    InspectionState,
)
from inspection_agent.artifact_policy import ArtifactPolicy
from inspection_agent.mcp import MCPToolClient
from inspection_agent.mcp.server import LazyToolRegistry, create_server
from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult, RiskLevel
from inspection_agent.schemas.common import ToolError, ToolErrorEnvelope
from inspection_agent.schemas.report import ReportResult
from inspection_agent.schemas.vision import Defect, VisionRequest, VisionResult
from inspection_agent.tools.report_adapter import REQUIRED_REPORT_HEADINGS, ReportToolAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXED_IMAGE = PROJECT_ROOT / "data" / "original_data_9b" / "H8_4.jpg"
PIPELINE_FINGERPRINT = "phase8-mock-pipeline"


class ScriptedModel:
    supports_native_tool_calling = True

    def __init__(self, *turns: AgentTurn) -> None:
        self._turns = list(turns)

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, object]],
    ) -> AgentTurn:
        if not self._turns:
            raise AssertionError("No scripted model response remains.")
        return self._turns.pop(0)


class DynamicVisionTool:
    def __init__(self, template: VisionResult) -> None:
        self.template = template
        self.requests: list[VisionRequest] = []

    def __call__(self, request: VisionRequest) -> VisionResult:
        self.requests.append(request)
        payload = self.template.model_dump(mode="python")
        payload["image_id"] = f"image-{request.expected_image_sha256[:12]}"
        payload["image_hash"] = request.expected_image_sha256
        payload["metadata"]["pipeline_fingerprint"] = PIPELINE_FINGERPRINT
        return VisionResult.model_validate(payload)


class DynamicAnalysisTool:
    def __init__(self) -> None:
        self.requests: list[AnalysisRequest] = []

    def __call__(self, request: AnalysisRequest) -> AnalysisResult:
        self.requests.append(request)
        return AnalysisResult(
            analysis_id=f"analysis-{uuid4().hex}",
            source_vision_cache_key=request.vision_result.cache_key,
            target_defect_ids=request.target_defect_ids,
            user_question=request.user_question,
            summary="当前最大水渍需要持续观察。",
            risk_level=RiskLevel.MEDIUM,
            reasoning_summary="检测事实显示其像素面积和占图比例在当前图片中最大。",
            maintenance_advice=("安排现场人工复核",),
            reinspection_advice=("记录后续面积变化",),
            assumptions=("未获得物理标定信息",),
            warnings=("工程风险结论待人工确认",),
            generated_at=datetime.now(timezone.utc),
        )


class StaticReportPipeline:
    def generate_agent_report(self, report_data) -> str:  # type: ignore[no-untyped-def]
        return "\n\n".join(
            [
                REQUIRED_REPORT_HEADINGS[0],
                f"{REQUIRED_REPORT_HEADINGS[1]}\n测试巡检",
                f"{REQUIRED_REPORT_HEADINGS[2]}\n检测到水渍。",
                f"{REQUIRED_REPORT_HEADINGS[3]}\n共 2 处。",
                f"{REQUIRED_REPORT_HEADINGS[4]}\n风险分析见当前 AnalysisResult。",
                f"{REQUIRED_REPORT_HEADINGS[5]}\n人工复核。",
                f"{REQUIRED_REPORT_HEADINGS[6]}\n定期复检。",
                f"{REQUIRED_REPORT_HEADINGS[7]}\n建立维修记录。",
            ]
        )


class DisconnectedClient:
    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None):
        raise ConnectionError("MCP transport disconnected")


def _tool_turn(name: str, arguments: dict[str, Any], call_id: str) -> AgentTurn:
    return AgentTurn(
        tool_calls=(
            AgentToolCall(
                call_id=call_id,
                name=name,
                arguments_json=json.dumps(arguments),
            ),
        )
    )


def _two_water_stains(template: VisionResult) -> VisionResult:
    first_payload = template.defects[0].model_dump(mode="python")
    first_payload.update(defect_id="water-001", class_name="Water Stain", area_px=120)
    second_payload = template.defects[0].model_dump(mode="python")
    second_payload.update(
        defect_id="water-002",
        class_name="Water Stain",
        bbox_xyxy_px=(50.0, 40.0, 100.0, 120.0),
        area_px=300,
        area_ratio=0.03,
    )
    payload = template.model_dump(mode="python")
    payload["defects"] = (
        Defect.model_validate(first_payload),
        Defect.model_validate(second_payload),
    )
    payload["statistics"].update(
        total_defects=2,
        counts_by_class={"Water Stain": 2},
        total_area_px=420,
        covered_area_ratio=0.042,
    )
    return VisionResult.model_validate(payload)


def _policy(tmp_path: Path) -> ArtifactPolicy:
    return ArtifactPolicy(
        artifact_root=tmp_path / "artifacts",
        allowed_image_roots=(PROJECT_ROOT / "data", tmp_path / "artifacts"),
    )


def _registry(template: VisionResult, policy: ArtifactPolicy):
    vision = DynamicVisionTool(template)
    analysis = DynamicAnalysisTool()
    report = ReportToolAdapter(StaticReportPipeline(), policy)
    registry = LazyToolRegistry(
        vision_factory=lambda: vision,
        analysis_factory=lambda: analysis,
        report_factory=lambda: report,
    )
    return registry, vision, analysis


def test_four_round_agent_session_crosses_real_mcp_protocol(
    tmp_path, vision_result, caplog
) -> None:
    template = _two_water_stains(vision_result)
    policy = _policy(tmp_path)
    registry, vision_tool, analysis_tool = _registry(template, policy)
    server = create_server(registry)
    model = ScriptedModel(
        _tool_turn("vision_tool", {}, "vision-1"),
        AgentTurn(content="检测完成，共发现 2 处水渍。"),
        AgentTurn(content="当前共有 2 处水渍。"),
        _tool_turn(
            "analysis_tool",
            {"scope": "selected", "target_defect_ids": ["water-002"]},
            "analysis-1",
        ),
        AgentTurn(content="最大的水渍为中风险推断，需人工确认。"),
        _tool_turn(
            "report_tool",
            {"require_risk_analysis": True, "user_requirements": "巡检报告"},
            "report-1",
        ),
        AgentTurn(content="正式巡检报告已生成。"),
    )
    state = InspectionState(session_id="phase8-four-rounds")

    async def scenario() -> list:
        async with Client(server) as mcp_client:
            runtime = AgentRuntime(
                state=state,
                tools=MCPToolClient(mcp_client),
                artifact_policy=policy,
                pipeline_fingerprint=PIPELINE_FINGERPRINT,
            )
            agent = InspectionAgent(model=model, runtime=runtime)
            return [
                await agent.run("检测这张隧道图片。", image_path=str(FIXED_IMAGE)),
                await agent.run("一共有几个水渍？"),
                await agent.run("其中最大的严重吗？"),
                await agent.run("生成一份巡检报告。"),
            ]

    with caplog.at_level(logging.INFO, logger="inspection_agent.agent.agent"):
        responses = asyncio.run(scenario())

    assert [response.finish_reason for response in responses] == ["completed"] * 4
    assert len(vision_tool.requests) == 1
    assert len(analysis_tool.requests) == 1
    assert analysis_tool.requests[0].target_defect_ids == ("water-002",)
    assert [item.name for response in responses for item in response.tool_executions] == [
        "vision_tool",
        "analysis_tool",
        "report_tool",
    ]
    assert state.current_defect_id == "water-002"
    assert state.current_analysis_id is not None
    report = state.get_current_report_result()
    assert report is not None
    report_path = policy.resolve_artifact_reference(report.markdown_path.relative_path)
    assert report_path.is_file()
    assert report_path.is_relative_to(policy.artifact_root.resolve())
    assert report.source_vision_cache_key == state.current_image.cache_key
    assert report.source_analysis_ids == (state.current_analysis_id,)
    assert InspectionState.model_validate_json(state.model_dump_json()) == state
    log_messages = [record.getMessage() for record in caplog.records]
    assert sum("inspection_tool_call_started" in message for message in log_messages) == 3
    assert sum("inspection_tool_call_completed" in message for message in log_messages) == 3


def test_disconnected_mcp_returns_error_without_retry_or_state_pollution(
    tmp_path, vision_result
) -> None:
    policy = _policy(tmp_path)
    controlled = policy.artifact_root / "uploads" / "old.jpg"
    controlled.parent.mkdir(parents=True)
    controlled.write_bytes(b"old-valid-image")
    old_payload = vision_result.model_dump(mode="python")
    old_payload["image_hash"] = hashlib.sha256(controlled.read_bytes()).hexdigest()
    old_payload["metadata"]["pipeline_fingerprint"] = PIPELINE_FINGERPRINT
    old_result = VisionResult.model_validate(old_payload)
    state = InspectionState(session_id="phase8-disconnect")
    state.set_vision_result(old_result, controlled)
    model = ScriptedModel(
        _tool_turn("vision_tool", {}, "disconnected-1"),
        AgentTurn(content="MCP 已断开，本轮检测未完成。"),
    )
    runtime = AgentRuntime(
        state=state,
        tools=MCPToolClient(DisconnectedClient()),
        artifact_policy=policy,
        pipeline_fingerprint=PIPELINE_FINGERPRINT,
    )
    agent = InspectionAgent(model=model, runtime=runtime)

    response = asyncio.run(agent.run("检测新图片", image_path=str(FIXED_IMAGE)))

    assert len(response.tool_executions) == 1
    assert response.tool_executions[0].error.code == "MCP_CALL_FAILED"
    assert state.get_current_vision_result() == old_result
    assert state.current_image.image_hash == old_result.image_hash


def test_parallel_sessions_keep_all_derived_state_separate(tmp_path, vision_result) -> None:
    template = _two_water_stains(vision_result)
    policy = _policy(tmp_path)
    registry, vision_tool, analysis_tool = _registry(template, policy)
    server = create_server(registry)
    second_image = policy.artifact_root / "uploads" / "second.jpg"
    second_image.parent.mkdir(parents=True)
    second_image.write_bytes(b"a different fixed session image")

    def model(prefix: str) -> ScriptedModel:
        return ScriptedModel(
            _tool_turn("vision_tool", {}, f"{prefix}-v"),
            _tool_turn("analysis_tool", {"scope": "all"}, f"{prefix}-a"),
            _tool_turn("report_tool", {"require_risk_analysis": True}, f"{prefix}-r"),
            AgentTurn(content=f"{prefix} complete"),
        )

    first_state = InspectionState(session_id="parallel-one")
    second_state = InspectionState(session_id="parallel-two")

    async def scenario() -> tuple:
        async with Client(server) as first_client, Client(server) as second_client:
            first_agent = InspectionAgent(
                model=model("one"),
                runtime=AgentRuntime(
                    state=first_state,
                    tools=MCPToolClient(first_client),
                    artifact_policy=policy,
                    pipeline_fingerprint=PIPELINE_FINGERPRINT,
                ),
            )
            second_agent = InspectionAgent(
                model=model("two"),
                runtime=AgentRuntime(
                    state=second_state,
                    tools=MCPToolClient(second_client),
                    artifact_policy=policy,
                    pipeline_fingerprint=PIPELINE_FINGERPRINT,
                ),
            )
            return await asyncio.gather(
                first_agent.run("完成全流程", image_path=str(FIXED_IMAGE)),
                second_agent.run("完成全流程", image_path=str(second_image)),
            )

    first_response, second_response = asyncio.run(scenario())

    assert first_response.finish_reason == second_response.finish_reason == "completed"
    assert len(vision_tool.requests) == len(analysis_tool.requests) == 2
    assert first_state.current_image.image_hash != second_state.current_image.image_hash
    assert set(first_state.vision_results_by_cache_key).isdisjoint(
        second_state.vision_results_by_cache_key
    )
    assert first_state.current_analysis_id != second_state.current_analysis_id
    assert first_state.current_report_id != second_state.current_report_id
    for state in (first_state, second_state):
        report = state.get_current_report_result()
        assert report.source_vision_cache_key == state.current_image.cache_key
        assert report.source_analysis_ids == (state.current_analysis_id,)
