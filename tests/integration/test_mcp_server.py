from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from mcp import Client, StdioServerParameters

from inspection_agent.mcp.server import LazyToolRegistry, create_server
from inspection_agent.schemas.analysis import AnalysisResult, RiskLevel
from inspection_agent.schemas.common import ArtifactReference, ToolError, ToolErrorEnvelope
from inspection_agent.schemas.report import ReportRequest, ReportResult
from inspection_agent.schemas.vision import VisionRequest, VisionResult


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SpyTool:
    def __init__(self, result) -> None:
        self.result = result
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.result


def _analysis(vision_result: VisionResult) -> AnalysisResult:
    return AnalysisResult(
        analysis_id="analysis-mcp",
        source_vision_cache_key=vision_result.cache_key,
        target_defect_ids=tuple(defect.defect_id for defect in vision_result.defects),
        user_question="分析风险",
        summary="当前证据不足。",
        risk_level=RiskLevel.UNKNOWN,
        reasoning_summary="需要现场复核。",
        generated_at=datetime.now(timezone.utc),
    )


def _report(vision_result: VisionResult, analysis: AnalysisResult) -> ReportResult:
    return ReportResult(
        report_id="report-mcp",
        markdown_path=ArtifactReference(
            artifact_id="report-mcp",
            relative_path="reports/report-mcp.md",
            media_type="text/markdown",
        ),
        markdown_content="# 隧道巡检与运维报告",
        source_vision_cache_key=vision_result.cache_key,
        source_analysis_ids=(analysis.analysis_id,),
        generated_at=datetime.now(timezone.utc),
    )


def _vision_request(vision_result: VisionResult) -> VisionRequest:
    return VisionRequest(
        image_reference=ArtifactReference(
            artifact_id="image-mcp",
            relative_path="uploads/image-mcp.jpg",
            media_type="image/jpeg",
        ),
        expected_image_sha256=vision_result.image_hash,
    )


def _registry(vision_tool, analysis_tool, report_tool, *, timeouts=None):
    return LazyToolRegistry(
        vision_factory=lambda: vision_tool,
        analysis_factory=lambda: analysis_tool,
        report_factory=lambda: report_tool,
        timeouts=timeouts,
    )


def test_discovers_exactly_three_stable_tools(vision_result) -> None:
    analysis = _analysis(vision_result)
    server = create_server(
        _registry(
            SpyTool(vision_result),
            SpyTool(analysis),
            SpyTool(_report(vision_result, analysis)),
        )
    )

    async def scenario() -> None:
        async with Client(server) as client:
            listed = await client.list_tools()
            tools = {tool.name: tool for tool in listed.tools}

            assert set(tools) == {"vision_tool", "analysis_tool", "report_tool"}
            for tool in tools.values():
                assert tool.description
                assert tool.input_schema["required"] == ["request"]
                request_schema = tool.input_schema["$defs"][
                    tool.input_schema["properties"]["request"]["$ref"].split("/")[-1]
                ]
                assert request_schema["additionalProperties"] is False
                assert tool.output_schema is not None
                assert "result" in tool.output_schema["properties"]
            assert "物理尺寸" in tools["vision_tool"].description
            assert "可追溯分析" in tools["analysis_tool"].description
            assert "Markdown" in tools["report_tool"].description

    asyncio.run(scenario())


def test_all_tools_are_callable_and_results_round_trip_json(vision_result) -> None:
    analysis = _analysis(vision_result)
    report = _report(vision_result, analysis)
    vision_tool = SpyTool(vision_result)
    analysis_tool = SpyTool(analysis)
    report_tool = SpyTool(report)
    server = create_server(_registry(vision_tool, analysis_tool, report_tool))

    async def scenario() -> None:
        async with Client(server) as client:
            vision_call = await client.call_tool(
                "vision_tool",
                {"request": _vision_request(vision_result).model_dump(mode="json")},
            )
            assert vision_call.is_error is False
            restored_vision = VisionResult.model_validate(
                vision_call.structured_content["result"]
            )
            assert restored_vision == vision_result

            analysis_request = {
                "vision_result": restored_vision.model_dump(mode="json"),
                "user_question": "分析风险",
            }
            analysis_call = await client.call_tool(
                "analysis_tool", {"request": analysis_request}
            )
            assert analysis_call.is_error is False
            restored_analysis = AnalysisResult.model_validate(
                analysis_call.structured_content["result"]
            )
            assert restored_analysis == analysis

            report_request = ReportRequest(
                vision_result=restored_vision,
                analysis_result=restored_analysis,
            )
            report_call = await client.call_tool(
                "report_tool",
                {"request": report_request.model_dump(mode="json")},
            )
            assert report_call.is_error is False
            assert ReportResult.model_validate(
                report_call.structured_content["result"]
            ) == report

        assert len(vision_tool.requests) == 1
        assert len(analysis_tool.requests) == 1
        assert len(report_tool.requests) == 1

    asyncio.run(scenario())


def test_invalid_parameters_return_mcp_validation_error(vision_result) -> None:
    analysis = _analysis(vision_result)
    server = create_server(
        _registry(
            SpyTool(vision_result),
            SpyTool(analysis),
            SpyTool(_report(vision_result, analysis)),
        )
    )

    async def scenario() -> None:
        async with Client(server) as client:
            missing_request = await client.call_tool("vision_tool", {})
            traversal = await client.call_tool(
                "vision_tool",
                {
                    "request": {
                        "image_reference": {
                            "artifact_id": "bad",
                            "relative_path": "../secret.jpg",
                        },
                        "expected_image_sha256": "a" * 64,
                    }
                },
            )
            assert missing_request.is_error is True
            assert traversal.is_error is True

    asyncio.run(scenario())


def test_structured_tool_error_crosses_mcp_boundary(vision_result) -> None:
    failure = ToolErrorEnvelope(
        error=ToolError(
            code="INVALID_IMAGE_REFERENCE",
            message="Image reference is outside the allowed root.",
        )
    )
    analysis = _analysis(vision_result)
    server = create_server(
        _registry(
            SpyTool(failure),
            SpyTool(analysis),
            SpyTool(_report(vision_result, analysis)),
        )
    )

    async def scenario() -> None:
        async with Client(server) as client:
            result = await client.call_tool(
                "vision_tool",
                {"request": _vision_request(vision_result).model_dump(mode="json")},
            )
            envelope = ToolErrorEnvelope.model_validate(
                result.structured_content["result"]
            )
            assert result.is_error is False
            assert envelope.error.code == "INVALID_IMAGE_REFERENCE"

    asyncio.run(scenario())


def test_registry_loads_once_and_maps_timeout_to_stable_error(vision_result) -> None:
    factory_calls = []

    class SlowVisionTool:
        def __call__(self, request):
            time.sleep(0.05)
            return vision_result

    def vision_factory():
        factory_calls.append(True)
        return SlowVisionTool()

    analysis = _analysis(vision_result)
    registry = LazyToolRegistry(
        vision_factory=vision_factory,
        analysis_factory=lambda: SpyTool(analysis),
        report_factory=lambda: SpyTool(_report(vision_result, analysis)),
        timeouts={"vision_tool": 0.001},
    )
    server = create_server(registry)

    async def scenario() -> None:
        async with Client(server) as client:
            await client.list_tools()
            assert factory_calls == []
            result = await client.call_tool(
                "vision_tool",
                {"request": _vision_request(vision_result).model_dump(mode="json")},
            )
            envelope = ToolErrorEnvelope.model_validate(
                result.structured_content["result"]
            )
            assert envelope.error.code == "MCP_TOOL_TIMEOUT"
            assert envelope.error.retryable is True
            assert factory_calls == [True]

    asyncio.run(scenario())


def test_registry_reuses_successfully_loaded_tool_instance(vision_result) -> None:
    factory_calls = []
    vision_tool = SpyTool(vision_result)
    analysis = _analysis(vision_result)

    def vision_factory():
        factory_calls.append(True)
        return vision_tool

    server = create_server(
        LazyToolRegistry(
            vision_factory=vision_factory,
            analysis_factory=lambda: SpyTool(analysis),
            report_factory=lambda: SpyTool(_report(vision_result, analysis)),
        )
    )

    async def scenario() -> None:
        arguments = {
            "request": _vision_request(vision_result).model_dump(mode="json")
        }
        async with Client(server) as client:
            await client.call_tool("vision_tool", arguments)
            await client.call_tool("vision_tool", arguments)

        assert factory_calls == [True]
        assert len(vision_tool.requests) == 2

    asyncio.run(scenario())


def test_factory_failure_maps_to_stable_server_error(vision_result) -> None:
    analysis = _analysis(vision_result)

    def unavailable():
        raise RuntimeError("model unavailable")

    server = create_server(
        LazyToolRegistry(
            vision_factory=unavailable,
            analysis_factory=lambda: SpyTool(analysis),
            report_factory=lambda: SpyTool(_report(vision_result, analysis)),
        )
    )

    async def scenario() -> None:
        async with Client(server) as client:
            result = await client.call_tool(
                "vision_tool",
                {"request": _vision_request(vision_result).model_dump(mode="json")},
            )
            envelope = ToolErrorEnvelope.model_validate(
                result.structured_content["result"]
            )
            assert envelope.error.code == "MCP_TOOL_UNAVAILABLE"
            assert envelope.error.retryable is True

    asyncio.run(scenario())


def test_server_does_not_store_session_state_or_cross_request_results(vision_result) -> None:
    class EchoIdentityVisionTool:
        def __call__(self, request):
            return vision_result.model_copy(
                update={"image_hash": request.expected_image_sha256}
            )

    analysis = _analysis(vision_result)
    registry = _registry(
        EchoIdentityVisionTool(),
        SpyTool(analysis),
        SpyTool(_report(vision_result, analysis)),
    )
    server = create_server(registry)

    async def scenario() -> None:
        async with Client(server) as first_client:
            first_request = _vision_request(vision_result)
            first = await first_client.call_tool(
                "vision_tool", {"request": first_request.model_dump(mode="json")}
            )
        async with Client(server) as second_client:
            second_request = first_request.model_copy(
                update={"expected_image_sha256": "b" * 64}
            )
            second = await second_client.call_tool(
                "vision_tool", {"request": second_request.model_dump(mode="json")}
            )

        assert first.structured_content["result"]["image_hash"] == "a" * 64
        assert second.structured_content["result"]["image_hash"] == "b" * 64
        assert not hasattr(registry, "inspection_state")

    asyncio.run(scenario())


def test_stdio_server_discovers_tools_without_loading_models() -> None:
    async def scenario() -> None:
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "inspection_agent.mcp.server"],
            cwd=PROJECT_ROOT,
        )
        async with Client(parameters) as client:
            listed = await client.list_tools()
            assert {tool.name for tool in listed.tools} == {
                "vision_tool",
                "analysis_tool",
                "report_tool",
            }

    asyncio.run(scenario())
