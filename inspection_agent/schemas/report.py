"""Contracts for Markdown inspection report generation."""

from __future__ import annotations

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from inspection_agent.schemas.analysis import AnalysisResult
from inspection_agent.schemas.common import (
    SCHEMA_VERSION,
    ArtifactReference,
    Location,
    NonEmptyString,
    SchemaVersion,
)
from inspection_agent.schemas.vision import VisionResult


class ReportRequest(BaseModel):
    """Minimal input contract for the future report tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = SCHEMA_VERSION
    vision_result: VisionResult
    analysis_result: AnalysisResult | None = None
    location: Location | None = None
    user_requirements: NonEmptyString | None = Field(default=None, max_length=4096)
    require_risk_analysis: bool = False

    @model_validator(mode="after")
    def validate_analysis_provenance(self) -> "ReportRequest":
        if (
            self.analysis_result is not None
            and self.analysis_result.source_vision_cache_key != self.vision_result.cache_key
        ):
            raise ValueError("analysis_result was not derived from this VisionResult")
        return self


class ReportResult(BaseModel):
    """Versioned Markdown report and the exact inputs from which it was derived."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = SCHEMA_VERSION
    report_id: NonEmptyString = Field(max_length=128)
    markdown_path: ArtifactReference
    markdown_content: NonEmptyString
    source_vision_cache_key: NonEmptyString = Field(max_length=1024)
    source_analysis_ids: tuple[NonEmptyString, ...] = ()
    generated_at: AwareDatetime
