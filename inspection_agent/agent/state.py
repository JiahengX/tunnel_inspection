"""In-memory, single-session state contract for the inspection agent."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from inspection_agent.schemas.analysis import AnalysisResult
from inspection_agent.schemas.common import SCHEMA_VERSION, Location, NonEmptyString, SchemaVersion, Sha256
from inspection_agent.schemas.report import ReportResult
from inspection_agent.schemas.vision import VisionResult


class CurrentImage(BaseModel):
    """Internal pointer to the image currently discussed in one session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_id: NonEmptyString = Field(max_length=256)
    image_hash: Sha256
    image_path: Path
    pipeline_fingerprint: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=512),
    ]

    @property
    def cache_key(self) -> str:
        return f"{self.image_hash}:{self.pipeline_fingerprint}"


class ConversationMessage(BaseModel):
    """One bounded message retained only for current-session reference resolution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: NonEmptyString = Field(max_length=8192)


class ConversationContext(BaseModel):
    """Bounded context; it is not long-term memory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str = Field(default="", max_length=8192)
    recent_messages: tuple[ConversationMessage, ...] = Field(default=(), max_length=20)


class InspectionState(BaseModel):
    """Serializable application-owned state for one in-memory conversation session."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    schema_version: SchemaVersion = SCHEMA_VERSION
    session_id: NonEmptyString = Field(max_length=128)
    current_image: CurrentImage | None = None
    location: Location | None = None
    current_defect_id: NonEmptyString | None = Field(default=None, max_length=128)
    vision_results_by_cache_key: dict[str, VisionResult] = Field(default_factory=dict)
    analysis_results_by_id: dict[str, AnalysisResult] = Field(default_factory=dict)
    report_results_by_id: dict[str, ReportResult] = Field(default_factory=dict)
    conversation_context: ConversationContext = Field(default_factory=ConversationContext)

    @model_validator(mode="after")
    def validate_state_references(self) -> "InspectionState":
        for cache_key, result in self.vision_results_by_cache_key.items():
            if cache_key != result.cache_key:
                raise ValueError("vision result map key must match VisionResult.cache_key")
        for analysis_id, result in self.analysis_results_by_id.items():
            if analysis_id != result.analysis_id:
                raise ValueError("analysis result map key must match AnalysisResult.analysis_id")
        for report_id, result in self.report_results_by_id.items():
            if report_id != result.report_id:
                raise ValueError("report result map key must match ReportResult.report_id")

        if self.current_defect_id is not None:
            if self.current_image is None:
                raise ValueError("current_defect_id requires current_image")
            current_result = self.vision_results_by_cache_key.get(self.current_image.cache_key)
            if current_result is None:
                raise ValueError("current_defect_id requires a cached result for current_image")
            if self.current_defect_id not in {defect.defect_id for defect in current_result.defects}:
                raise ValueError("current_defect_id must belong to the current VisionResult")
        return self
