"""Contracts for evidence-backed defect analysis."""

from __future__ import annotations

from enum import StrEnum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from inspection_agent.schemas.common import (
    SCHEMA_VERSION,
    ArtifactReference,
    Location,
    NonEmptyString,
    SchemaVersion,
    SourceReference,
)
from inspection_agent.schemas.vision import VisionResult


class RiskLevel(StrEnum):
    """Conservative first-version risk classification."""

    UNKNOWN = "unknown"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AnalysisRequest(BaseModel):
    """Minimal input contract for the future analysis tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = SCHEMA_VERSION
    vision_result: VisionResult
    user_question: NonEmptyString = Field(max_length=4096)
    target_defect_ids: tuple[NonEmptyString, ...] = ()
    location: Location | None = None
    original_image_reference: ArtifactReference | None = None

    @model_validator(mode="after")
    def validate_target_defects(self) -> "AnalysisRequest":
        available = {defect.defect_id for defect in self.vision_result.defects}
        missing = set(self.target_defect_ids) - available
        if missing:
            raise ValueError(f"target_defect_ids are not present in VisionResult: {sorted(missing)}")
        if len(self.target_defect_ids) != len(set(self.target_defect_ids)):
            raise ValueError("target_defect_ids cannot contain duplicates")
        return self


class AnalysisResult(BaseModel):
    """Validated analysis output with explicit provenance and uncertainty."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = SCHEMA_VERSION
    analysis_id: NonEmptyString = Field(max_length=128)
    source_vision_cache_key: NonEmptyString = Field(max_length=1024)
    target_defect_ids: tuple[NonEmptyString, ...] = ()
    user_question: NonEmptyString = Field(max_length=4096)
    summary: NonEmptyString = Field(max_length=8192)
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    reasoning_summary: NonEmptyString = Field(max_length=8192)
    maintenance_advice: tuple[NonEmptyString, ...] = ()
    reinspection_advice: tuple[NonEmptyString, ...] = ()
    references: tuple[SourceReference, ...] = ()
    assumptions: tuple[NonEmptyString, ...] = ()
    warnings: tuple[NonEmptyString, ...] = ()
    generated_at: AwareDatetime
