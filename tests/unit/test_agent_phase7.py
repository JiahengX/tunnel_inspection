from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inspection_agent.agent import (
    AgentRuntime,
    AgentToolCall,
    AgentTurn,
    InspectionAgent,
    InspectionState,
)
from inspection_agent.artifact_policy import ArtifactPolicy
from inspection_agent.schemas.analysis import AnalysisResult, RiskLevel
from inspection_agent.schemas.common import ArtifactReference, ToolError, ToolErrorEnvelope
from inspection_agent.schemas.report import ReportResult
from inspection_agent.schemas.vision import Defect, VisionResult


class ScriptedModel:
    supports_native_tool_calling = True

    def __init__(self, *turns: AgentTurn) -> None:
        self.turns = list(turns)
        self.messages: list[list[dict[str, Any]]] = []

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, object]],
    ) -> AgentTurn:
        self.messages.append(list(messages))
        assert {tool["function"]["name"] for tool in tools} == {  # type: ignore[index]
            "vision_tool",
            "analysis_tool",
            "report_tool",
        }
        if not self.turns:
            raise AssertionError("scripted model has no response left")
        return self.turns.pop(0)


class UnsupportedModel(ScriptedModel):
    supports_native_tool_calling = False


class SlowModel(ScriptedModel):
    async def complete(self, messages, tools) -> AgentTurn:  # type: ignore[no-untyped-def]
        await asyncio.sleep(0.1)
        return AgentTurn(content="late")


class FakeTools:
    def __init__(self, vision_result: VisionResult) -> None:
        self.vision_result = vision_result
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.failures: dict[str, ToolErrorEnvelope] = {}

    async def call_tool(self, name: str, request: dict[str, Any]) -> Any:
        self.calls.append((name, request))
        if name in self.failures:
            return self.failures[name]
        if name == "vision_tool":
            return self.vision_result
        if name == "analysis_tool":
            vision = request["vision_result"]
            return AnalysisResult(
                analysis_id=f"analysis-{len(self.calls)}",
                source_vision_cache_key=(
                    f"{vision['image_hash']}:{vision['metadata']['pipeline_fingerprint']}"
                ),
                target_defect_ids=tuple(request["target_defect_ids"]),
                user_question=request["user_question"],
                summary="需要持续观察。",
                risk_level=RiskLevel.MEDIUM,
                reasoning_summary="基于当前检测事实的保守推断。",
                maintenance_advice=("安排人工复核",),
                generated_at=datetime.now(timezone.utc),
            )
        if name == "report_tool":
            vision = request["vision_result"]
            analysis = request.get("analysis_result")
            report_id = f"report-{len(self.calls)}"
            return ReportResult(
                report_id=report_id,
                markdown_path=ArtifactReference(
                    artifact_id=report_id,
                    relative_path=f"reports/{report_id}.md",
                    media_type="text/markdown",
                    sha256="b" * 64,
                ),
                markdown_content="# 正式巡检报告",
                source_vision_cache_key=(
                    f"{vision['image_hash']}:{vision['metadata']['pipeline_fingerprint']}"
                ),
                source_analysis_ids=() if analysis is None else (analysis["analysis_id"],),
                generated_at=datetime.now(timezone.utc),
            )
        raise AssertionError(name)


def _call(name: str, arguments: dict[str, Any], number: int = 1) -> AgentTurn:
    return AgentTurn(
        tool_calls=(
            AgentToolCall(
                call_id=f"call-{number}",
                name=name,
                arguments_json=json.dumps(arguments),
            ),
        )
    )


def _vision_for_file(base: VisionResult, path: Path, *, defects=None) -> VisionResult:
    payload = base.model_dump(mode="python")
    payload["image_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()
    payload["image_id"] = f"image-{payload['image_hash'][:8]}"
    payload["metadata"]["pipeline_fingerprint"] = "phase7-pipeline"
    if defects is not None:
        payload["defects"] = defects
        payload["statistics"]["total_defects"] = len(defects)
        payload["statistics"]["total_area_px"] = sum(item.area_px for item in defects)
        payload["statistics"]["covered_area_ratio"] = sum(item.area_ratio for item in defects)
        counts: dict[str, int] = {}
        for item in defects:
            counts[item.class_name] = counts.get(item.class_name, 0) + 1
        payload["statistics"]["counts_by_class"] = counts
    return VisionResult.model_validate(payload)


def _setup(tmp_path: Path, vision_result: VisionResult, model: ScriptedModel, **agent_options):
    incoming = tmp_path / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    artifacts = tmp_path / "artifacts"
    policy = ArtifactPolicy(artifact_root=artifacts, allowed_image_roots=(incoming, artifacts))
    tools = FakeTools(vision_result)
    state = InspectionState(session_id="phase7-session")
    runtime = AgentRuntime(
        state=state,
        tools=tools,
        artifact_policy=policy,
        pipeline_fingerprint="phase7-pipeline",
    )
    agent = InspectionAgent(model=model, runtime=runtime, **agent_options)
    return agent, runtime, tools, incoming


def test_detection_calls_vision_and_saves_result(tmp_path, vision_result) -> None:
    image = tmp_path / "image.jpg"
    image.write_bytes(b"phase7-image")
    expected = _vision_for_file(vision_result, image)
    model = ScriptedModel(_call("vision_tool", {}), AgentTurn(content="检测到 1 处病害。"))
    agent, runtime, tools, incoming = _setup(tmp_path, expected, model)
    controlled_input = incoming / image.name
    controlled_input.write_bytes(image.read_bytes())

    response = asyncio.run(agent.run("检测这张图片", image_path=str(controlled_input)))

    assert response.finish_reason == "completed"
    assert [name for name, _ in tools.calls] == ["vision_tool"]
    assert runtime.state.get_current_vision_result() == expected


def test_cached_attachment_is_reused_without_mcp_vision_call(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "same.jpg"
    image.parent.mkdir()
    image.write_bytes(b"same")
    expected = _vision_for_file(vision_result, image)
    expected = expected.model_copy(
        update={
            "metadata": expected.metadata.model_copy(
                update={"timing_ms": {"yolo_inference_ms": 12.5}}
            )
        }
    )
    model = ScriptedModel(
        _call("vision_tool", {}, 1),
        AgentTurn(content="首次完成"),
        _call("vision_tool", {}, 2),
        AgentTurn(content="复用完成"),
    )
    agent, _, tools, _ = _setup(tmp_path, expected, model)

    first = asyncio.run(agent.run("检测", image_path=str(image)))
    second = asyncio.run(agent.run("再次查看", image_path=str(image)))

    assert [name for name, _ in tools.calls] == ["vision_tool"]
    assert first.tool_executions[0].cached is False
    assert first.tool_executions[0].duration_ms >= 0
    assert first.tool_executions[0].pipeline_timing_ms == {
        "yolo_inference_ms": 12.5
    }
    assert second.tool_executions[0].cached is True
    assert second.tool_executions[0].duration_ms >= 0
    assert second.tool_executions[0].pipeline_timing_ms == {}


def test_simple_fact_followup_uses_zero_tools_and_projection_has_no_path(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "fact.jpg"
    image.parent.mkdir()
    image.write_bytes(b"fact")
    expected = _vision_for_file(vision_result, image)
    model = ScriptedModel(_call("vision_tool", {}), AgentTurn(content="完成"), AgentTurn(content="面积为 120 像素。"))
    agent, runtime, tools, _ = _setup(tmp_path, expected, model)
    asyncio.run(agent.run("检测", image_path=str(image)))

    before = len(tools.calls)
    answer = asyncio.run(agent.run("这个病害有多大？"))

    assert len(tools.calls) == before
    assert answer.text == "面积为 120 像素。"
    assert "path" not in json.dumps(runtime.state_projection())


def test_risk_uses_current_defect_and_analysis(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "risk.jpg"
    image.parent.mkdir()
    image.write_bytes(b"risk")
    expected = _vision_for_file(vision_result, image)
    model = ScriptedModel(
        _call("vision_tool", {}),
        AgentTurn(content="完成"),
        _call("analysis_tool", {"scope": "current"}, 2),
        AgentTurn(content="属于中风险推断，需人工复核。"),
    )
    agent, runtime, tools, _ = _setup(tmp_path, expected, model)
    asyncio.run(agent.run("检测", image_path=str(image)))

    response = asyncio.run(agent.run("它严重吗？"))

    assert [name for name, _ in tools.calls] == ["vision_tool", "analysis_tool"]
    assert tools.calls[-1][1]["target_defect_ids"] == ["defect-001"]
    assert runtime.state.current_analysis_id is not None
    assert response.finish_reason == "completed"


def test_formal_report_reuses_current_vision_and_analysis(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "report.jpg"
    image.parent.mkdir()
    image.write_bytes(b"report")
    expected = _vision_for_file(vision_result, image)
    model = ScriptedModel(
        _call("vision_tool", {}), AgentTurn(content="v"),
        _call("analysis_tool", {"scope": "current"}, 2), AgentTurn(content="a"),
        _call("report_tool", {"require_risk_analysis": True}, 3), AgentTurn(content="报告已生成。"),
    )
    agent, runtime, tools, _ = _setup(tmp_path, expected, model)
    asyncio.run(agent.run("检测", image_path=str(image)))
    asyncio.run(agent.run("分析风险"))

    response = asyncio.run(agent.run("整理成正式报告"))

    assert [name for name, _ in tools.calls] == ["vision_tool", "analysis_tool", "report_tool"]
    assert tools.calls[-1][1]["analysis_result"]["analysis_id"] == runtime.state.current_analysis_id
    assert response.text == "报告已生成。"


def test_complex_prompt_is_planned_as_three_dynamic_tool_rounds(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "complex.jpg"
    image.parent.mkdir()
    image.write_bytes(b"complex")
    expected = _vision_for_file(vision_result, image)
    model = ScriptedModel(
        _call("vision_tool", {}, 1),
        _call("analysis_tool", {"scope": "all"}, 2),
        _call("report_tool", {"require_risk_analysis": True}, 3),
        AgentTurn(content="检测、分析和报告均已完成。"),
    )
    agent, runtime, tools, _ = _setup(tmp_path, expected, model)

    response = asyncio.run(agent.run("检测后分析风险并生成报告", image_path=str(image)))

    assert [name for name, _ in tools.calls] == ["vision_tool", "analysis_tool", "report_tool"]
    assert runtime.state.current_report_id is not None
    assert response.finish_reason == "completed"


def test_tool_error_is_returned_to_model_and_does_not_update_state(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "failed.jpg"
    image.parent.mkdir()
    image.write_bytes(b"failed")
    expected = _vision_for_file(vision_result, image)
    model = ScriptedModel(_call("vision_tool", {}), AgentTurn(content="检测失败，请稍后重试。"))
    agent, runtime, tools, _ = _setup(tmp_path, expected, model)
    tools.failures["vision_tool"] = ToolErrorEnvelope(
        error=ToolError(code="VISION_FAILED", message="backend failed", retryable=True)
    )

    response = asyncio.run(agent.run("检测", image_path=str(image)))

    assert response.tool_executions[0].error.code == "VISION_FAILED"
    assert runtime.state.current_image is None
    assert "VISION_FAILED" in model.messages[-1][-1]["content"]


def test_ambiguous_current_reference_is_not_sent_to_analysis_tool(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "ambiguous.jpg"
    image.parent.mkdir()
    image.write_bytes(b"ambiguous")
    first = vision_result.defects[0]
    second_payload = first.model_dump(mode="python")
    second_payload.update(defect_id="defect-002", area_px=60, area_ratio=0.006)
    expected = _vision_for_file(vision_result, image, defects=(first, Defect.model_validate(second_payload)))
    model = ScriptedModel(
        _call("vision_tool", {}), AgentTurn(content="完成"),
        _call("analysis_tool", {"scope": "current"}, 2),
        AgentTurn(content="请说明指的是 defect-001 还是 defect-002。"),
    )
    agent, runtime, tools, _ = _setup(tmp_path, expected, model)
    asyncio.run(agent.run("检测", image_path=str(image)))

    response = asyncio.run(agent.run("它严重吗？"))

    assert [name for name, _ in tools.calls] == ["vision_tool"]
    assert response.tool_executions[0].error.code == "AMBIGUOUS_DEFECT_REFERENCE"
    assert runtime.state.current_analysis_id is None


def test_switching_images_rejects_old_defect_id(tmp_path, vision_result) -> None:
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    old_image = incoming / "old.jpg"
    new_image = incoming / "new.jpg"
    old_image.write_bytes(b"old")
    new_image.write_bytes(b"new")
    old_result = _vision_for_file(vision_result, old_image)
    new_defect_data = vision_result.defects[0].model_dump(mode="python")
    new_defect_data["defect_id"] = "new-defect"
    new_result = _vision_for_file(
        vision_result, new_image, defects=(Defect.model_validate(new_defect_data),)
    )
    model = ScriptedModel(
        _call("vision_tool", {}, 1), AgentTurn(content="old"),
        _call("vision_tool", {}, 2), AgentTurn(content="new"),
        _call("analysis_tool", {"scope": "selected", "target_defect_ids": ["defect-001"]}, 3),
        AgentTurn(content="旧病害引用无效。"),
    )
    agent, runtime, tools, _ = _setup(tmp_path, old_result, model)
    asyncio.run(agent.run("检测旧图", image_path=str(old_image)))
    tools.vision_result = new_result
    asyncio.run(agent.run("检测新图", image_path=str(new_image)))

    response = asyncio.run(agent.run("分析刚才旧病害"))

    assert [name for name, _ in tools.calls].count("analysis_tool") == 0
    assert response.tool_executions[0].error.code == "INVALID_DEFECT_REFERENCE"
    assert runtime.state.current_defect_id == "new-defect"


def test_duplicate_calls_execute_gateway_once(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "duplicate.jpg"
    image.parent.mkdir()
    image.write_bytes(b"duplicate")
    expected = _vision_for_file(vision_result, image)
    model = ScriptedModel(
        AgentTurn(
            tool_calls=(
                AgentToolCall(call_id="a", name="vision_tool", arguments_json="{}"),
                AgentToolCall(call_id="b", name="vision_tool", arguments_json="{}"),
            )
        ),
        AgentTurn(content="已停止重复调用。"),
    )
    agent, _, tools, _ = _setup(tmp_path, expected, model)

    response = asyncio.run(agent.run("检测", image_path=str(image)))

    assert [name for name, _ in tools.calls] == ["vision_tool"]
    assert response.tool_executions[1].error.code == "DUPLICATE_TOOL_CALL"


def test_invalid_arguments_and_tool_limit_are_cut_off(tmp_path, vision_result) -> None:
    image = tmp_path / "incoming" / "guard.jpg"
    image.parent.mkdir()
    image.write_bytes(b"guard")
    expected = _vision_for_file(vision_result, image)
    invalid_model = ScriptedModel(
        _call("analysis_tool", {"scope": "selected", "extra": True}),
        AgentTurn(content="参数无效。"),
    )
    invalid_agent, _, invalid_tools, _ = _setup(tmp_path, expected, invalid_model)
    invalid = asyncio.run(invalid_agent.run("分析"))
    assert invalid.tool_executions[0].error.code == "INVALID_TOOL_ARGUMENTS"
    assert invalid_tools.calls == []

    limit_model = ScriptedModel(
        _call("vision_tool", {}, 1),
        _call("analysis_tool", {"scope": "all"}, 2),
    )
    limit_agent, _, limit_tools, _ = _setup(tmp_path / "limit", expected, limit_model, max_tool_calls=1)
    limit_input = tmp_path / "limit" / "incoming" / "guard.jpg"
    limit_input.parent.mkdir(parents=True, exist_ok=True)
    limit_input.write_bytes(b"guard")
    limited = asyncio.run(limit_agent.run("检测并分析", image_path=str(limit_input)))
    assert limited.error.code == "AGENT_TOOL_LIMIT"
    assert [name for name, _ in limit_tools.calls] == ["vision_tool"]


def test_total_timeout_stops_turn(tmp_path, vision_result) -> None:
    model = SlowModel()
    agent, _, tools, _ = _setup(
        tmp_path, vision_result, model, total_timeout_seconds=0.01
    )

    response = asyncio.run(agent.run("回答"))

    assert response.error.code == "AGENT_TIMEOUT"
    assert tools.calls == []


def test_stale_analysis_and_report_are_not_projected_after_image_switch(tmp_path, vision_result) -> None:
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    first_image = incoming / "one.jpg"
    second_image = incoming / "two.jpg"
    first_image.write_bytes(b"one")
    second_image.write_bytes(b"two")
    first_result = _vision_for_file(vision_result, first_image)
    second_result = _vision_for_file(vision_result, second_image)
    model = ScriptedModel(
        _call("vision_tool", {}, 1), AgentTurn(content="v1"),
        _call("analysis_tool", {"scope": "current"}, 2), AgentTurn(content="a1"),
        _call("report_tool", {"require_risk_analysis": True}, 3), AgentTurn(content="r1"),
        _call("vision_tool", {}, 4), AgentTurn(content="v2"),
    )
    agent, runtime, tools, _ = _setup(tmp_path, first_result, model)
    asyncio.run(agent.run("检测一", image_path=str(first_image)))
    asyncio.run(agent.run("分析一"))
    asyncio.run(agent.run("报告一"))
    tools.vision_result = second_result
    asyncio.run(agent.run("检测二", image_path=str(second_image)))

    projection = runtime.state_projection()
    if projection["vision"] is not None:
        assert "confidence" not in projection["vision"]["defects"][0]
    assert projection["analysis"] is None
    assert projection["report"] is None
    assert runtime.state.current_analysis_id is None
    assert runtime.state.current_report_id is None


def test_unsupported_model_and_fake_tool_json_cannot_execute_tools(tmp_path, vision_result) -> None:
    unsupported = UnsupportedModel(AgentTurn(content="unused"))
    agent, _, tools, _ = _setup(tmp_path, vision_result, unsupported)
    response = asyncio.run(agent.run("检测"))
    assert response.error.code == "NATIVE_TOOL_CALLING_REQUIRED"
    assert tools.calls == []

    fake_json = '{"name":"vision_tool","arguments":{}}'
    fake_model = ScriptedModel(AgentTurn(content=fake_json))
    fake_agent, _, fake_tools, _ = _setup(tmp_path / "fake", vision_result, fake_model)
    fake_response = asyncio.run(fake_agent.run("检测"))
    assert fake_response.text == fake_json
    assert fake_tools.calls == []
