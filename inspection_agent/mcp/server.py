"""MCP server exposing only the three application-level inspection tools."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from mcp.server import MCPServer
from pydantic import BaseModel, ConfigDict

from inspection_agent.artifact_policy import ArtifactPolicy, PROJECT_ROOT
from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult
from inspection_agent.schemas.common import ToolError, ToolErrorEnvelope
from inspection_agent.schemas.report import ReportRequest, ReportResult
from inspection_agent.schemas.vision import ImageQualityThresholds, VisionRequest, VisionResult
from inspection_agent.tools.contracts import AnalysisTool, ReportTool, VisionTool


ToolName = Literal["vision_tool", "analysis_tool", "report_tool"]
ToolFactory = Callable[[], VisionTool | AnalysisTool | ReportTool]


TOOL_DESCRIPTIONS = {
    "vision_tool": (
        "分析隧道图像并返回结构化视觉结果和像素级量测；没有相机标定时不提供或承诺物理尺寸。"
    ),
    "analysis_tool": (
        "基于已验证的 VisionResult、用户问题和可选领域知识，生成带来源版本和引用的可追溯分析。"
    ),
    "report_tool": (
        "根据 VisionResult、可选 AnalysisResult、位置和用户要求生成并保存正式 Markdown 报告。"
    ),
}


class MCPVisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    result: VisionResult | ToolErrorEnvelope


class MCPAnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    result: AnalysisResult | ToolErrorEnvelope


class MCPReportResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    result: ReportResult | ToolErrorEnvelope


class LazyToolRegistry:
    """Lazily construct and reuse stateless Tool adapters with bounded calls."""

    def __init__(
        self,
        *,
        vision_factory: Callable[[], VisionTool],
        analysis_factory: Callable[[], AnalysisTool],
        report_factory: Callable[[], ReportTool],
        timeouts: dict[ToolName, float] | None = None,
    ) -> None:
        self._factories: dict[ToolName, ToolFactory] = {
            "vision_tool": vision_factory,
            "analysis_tool": analysis_factory,
            "report_tool": report_factory,
        }
        self._instances: dict[ToolName, VisionTool | AnalysisTool | ReportTool] = {}
        self._instance_lock = threading.Lock()
        self._call_locks = {name: threading.Lock() for name in self._factories}
        self._timeouts: dict[ToolName, float] = {
            "vision_tool": 300.0,
            "analysis_tool": 90.0,
            "report_tool": 90.0,
        }
        if timeouts:
            self._timeouts.update(timeouts)
        if any(timeout <= 0 for timeout in self._timeouts.values()):
            raise ValueError("MCP tool timeouts must be positive.")

    async def invoke(
        self,
        name: ToolName,
        request: VisionRequest | AnalysisRequest | ReportRequest,
    ) -> VisionResult | AnalysisResult | ReportResult | ToolErrorEnvelope:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._execute, name, request),
                timeout=self._timeouts[name],
            )
        except TimeoutError:
            return _server_error(
                "MCP_TOOL_TIMEOUT",
                f"{name} exceeded its configured timeout.",
                retryable=True,
            )
        except Exception as exc:
            return _server_error(
                "MCP_TOOL_UNAVAILABLE",
                f"{name} could not be initialized or invoked: {exc}",
                retryable=True,
            )

    def _execute(
        self,
        name: ToolName,
        request: VisionRequest | AnalysisRequest | ReportRequest,
    ) -> VisionResult | AnalysisResult | ReportResult | ToolErrorEnvelope:
        tool = self._get(name)
        with self._call_locks[name]:
            return tool(request)  # type: ignore[arg-type]

    def _get(self, name: ToolName) -> VisionTool | AnalysisTool | ReportTool:
        instance = self._instances.get(name)
        if instance is not None:
            return instance
        with self._instance_lock:
            instance = self._instances.get(name)
            if instance is None:
                instance = self._factories[name]()
                self._instances[name] = instance
        return instance


def create_server(registry: LazyToolRegistry) -> MCPServer:
    """Create an MCP server without loading model or retrieval dependencies."""

    server = MCPServer(
        "tunnel-inspection",
        instructions=(
            "Expose only application-level tunnel inspection tools. Tool results are JSON contracts; "
            "conversation state and caches remain owned by the Agent Runtime."
        ),
    )

    @server.tool(
        name="vision_tool",
        description=TOOL_DESCRIPTIONS["vision_tool"],
        structured_output=True,
    )
    async def vision_tool(
        request: VisionRequest,
    ) -> MCPVisionResponse:
        result = await registry.invoke("vision_tool", request)
        return MCPVisionResponse(result=result)  # type: ignore[arg-type]

    @server.tool(
        name="analysis_tool",
        description=TOOL_DESCRIPTIONS["analysis_tool"],
        structured_output=True,
    )
    async def analysis_tool(
        request: AnalysisRequest,
    ) -> MCPAnalysisResponse:
        result = await registry.invoke("analysis_tool", request)
        return MCPAnalysisResponse(result=result)  # type: ignore[arg-type]

    @server.tool(
        name="report_tool",
        description=TOOL_DESCRIPTIONS["report_tool"],
        structured_output=True,
    )
    async def report_tool(
        request: ReportRequest,
    ) -> MCPReportResponse:
        result = await registry.invoke("report_tool", request)
        return MCPReportResponse(result=result)  # type: ignore[arg-type]

    return server


def build_default_registry() -> LazyToolRegistry:
    """Build lightweight factories for the stdio production entry point."""

    artifact_policy = ArtifactPolicy.repository_default()
    vision_config = _environment_path(
        "INSPECTION_VISION_CONFIG",
        PROJECT_ROOT / "pipelines" / "vision" / "configs" / "pipeline.yaml",
    )
    llm_config = _environment_path(
        "INSPECTION_LLM_CONFIG",
        PROJECT_ROOT / "pipelines" / "report" / "configs" / "report.yaml",
    )

    def build_vision_tool() -> VisionTool:
        from pipelines.vision.scripts.run_single import build_pipeline
        from inspection_agent.tools.vision_adapter import VisionToolAdapter

        config = _load_yaml(vision_config)
        args = argparse.Namespace(
            config=vision_config,
            output_dir=artifact_policy.artifact_root / "vision",
            yolo_weights=None,
            sam_checkpoint=None,
            encoder_checkpoint=None,
            adapter_checkpoint=None,
            adapter_position=None,
            adapter_layers=None,
            adapter_bottleneck_dim=None,
            train_target=None,
            yolo_device=None,
            sam_device=None,
        )
        pipeline = build_pipeline(args)
        thresholds = ImageQualityThresholds(**config["image_quality"])
        return VisionToolAdapter(
            pipeline=pipeline,
            artifact_policy=artifact_policy,
            pipeline_fingerprint=_vision_pipeline_fingerprint(vision_config, config),
            quality_thresholds=thresholds,
        )

    def build_analysis_tool() -> AnalysisTool:
        from inspection_agent.tools.analysis_tool import (
            AnalysisToolAdapter,
            OpenAICompatibleAnalysisLLM,
        )
        from inspection_agent.tools.rag_adapter import RagAdapter

        return AnalysisToolAdapter(
            llm=OpenAICompatibleAnalysisLLM.from_config(llm_config),
            rag_provider=RagAdapter(),
        )

    def build_report_tool() -> ReportTool:
        from inspection_agent.tools.report_adapter import ReportToolAdapter
        from pipelines.report.pipeline.report_pipeline import ReportPipeline

        config = _load_yaml(llm_config)
        return ReportToolAdapter(
            pipeline=ReportPipeline(config["llm"]),
            artifact_policy=artifact_policy,
        )

    return LazyToolRegistry(
        vision_factory=build_vision_tool,
        analysis_factory=build_analysis_tool,
        report_factory=build_report_tool,
        timeouts={
            "vision_tool": _environment_timeout("INSPECTION_VISION_TIMEOUT", 300.0),
            "analysis_tool": _environment_timeout("INSPECTION_ANALYSIS_TIMEOUT", 90.0),
            "report_tool": _environment_timeout("INSPECTION_REPORT_TIMEOUT", 90.0),
        },
    )


def _vision_pipeline_fingerprint(config_path: Path, config: dict[str, Any]) -> str:
    digest = hashlib.sha256(config_path.read_bytes())
    for section, key in (
        ("yolo", "weights"),
        ("sam", "checkpoint"),
        ("sam", "encoder_checkpoint"),
        ("sam", "adapter_checkpoint"),
    ):
        value = config.get(section, {}).get(key)
        if not value:
            continue
        path = Path(value)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        digest.update(str(path.resolve()).encode("utf-8"))
        if path.is_file():
            with path.open("rb") as artifact:
                for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
                    digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_vision_pipeline_fingerprint(config_path: str | Path) -> str:
    """Calculate the exact Vision cache identity used by the default server."""

    resolved = Path(config_path).expanduser().resolve(strict=True)
    return _vision_pipeline_fingerprint(resolved, _load_yaml(resolved))


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a mapping: {path}")
    return config


def _environment_path(name: str, default: Path) -> Path:
    configured = os.getenv(name)
    return Path(configured).expanduser().resolve() if configured else default.resolve()


def _environment_timeout(name: str, default: float) -> float:
    configured = os.getenv(name)
    return float(configured) if configured else default


def _server_error(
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


server = create_server(build_default_registry())


def main() -> None:
    """Serve inspection tools over stdio without writing protocol data to logs."""

    server.run("stdio", show_banner=False)


if __name__ == "__main__":
    main()
