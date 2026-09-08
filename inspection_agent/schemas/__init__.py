"""Versioned JSON-serializable contracts for the inspection agent."""

from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult, RiskLevel
from inspection_agent.schemas.common import (
    SCHEMA_VERSION,
    ArtifactReference,
    Location,
    SourceReference,
    ToolError,
    ToolErrorEnvelope,
)
from inspection_agent.schemas.report import ReportRequest, ReportResult
from inspection_agent.schemas.vision import (
    Defect,
    ImageQualityMetrics,
    ImageQualityThresholds,
    RelativePosition,
    VisionMetadata,
    VisionRequest,
    VisionResult,
    VisionStatistics,
)

__all__ = [
    "SCHEMA_VERSION",
    "AnalysisRequest",
    "AnalysisResult",
    "ArtifactReference",
    "Defect",
    "ImageQualityMetrics",
    "ImageQualityThresholds",
    "Location",
    "RelativePosition",
    "ReportRequest",
    "ReportResult",
    "RiskLevel",
    "SourceReference",
    "ToolError",
    "ToolErrorEnvelope",
    "VisionMetadata",
    "VisionRequest",
    "VisionResult",
    "VisionStatistics",
]
