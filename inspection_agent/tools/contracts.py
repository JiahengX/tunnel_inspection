"""Minimal callable interfaces for the three inspection tools."""

from __future__ import annotations

from typing import Protocol

from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult
from inspection_agent.schemas.common import ToolErrorEnvelope
from inspection_agent.schemas.report import ReportRequest, ReportResult
from inspection_agent.schemas.vision import VisionRequest, VisionResult


class VisionTool(Protocol):
    """Callable boundary implemented by the Phase 2 vision adapter."""

    def __call__(self, request: VisionRequest) -> VisionResult | ToolErrorEnvelope:
        """Analyze one registered image or return a structured tool error."""
        ...


class AnalysisTool(Protocol):
    """Callable boundary implemented by the Phase 4 analysis tool."""

    def __call__(self, request: AnalysisRequest) -> AnalysisResult | ToolErrorEnvelope:
        """Analyze existing vision facts or return a structured tool error."""
        ...


class ReportTool(Protocol):
    """Callable boundary implemented by the Phase 5 report adapter."""

    def __call__(self, request: ReportRequest) -> ReportResult | ToolErrorEnvelope:
        """Generate a report from validated inputs or return a structured tool error."""
        ...
