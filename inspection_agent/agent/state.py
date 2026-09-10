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
    current_analysis_id: NonEmptyString | None = Field(default=None, max_length=128)
    current_report_id: NonEmptyString | None = Field(default=None, max_length=128)
    vision_results_by_cache_key: dict[str, VisionResult] = Field(default_factory=dict)
    analysis_results_by_id: dict[str, AnalysisResult] = Field(default_factory=dict)
    report_results_by_id: dict[str, ReportResult] = Field(default_factory=dict)
    stale_report_ids: frozenset[NonEmptyString] = frozenset()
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
            if result.source_vision_cache_key not in self.vision_results_by_cache_key:
                raise ValueError("report result must reference a cached VisionResult")
            for analysis_id in result.source_analysis_ids:
                analysis = self.analysis_results_by_id.get(analysis_id)
                if analysis is None:
                    raise ValueError("report result must reference a stored AnalysisResult")
                if analysis.source_vision_cache_key != result.source_vision_cache_key:
                    raise ValueError("report and analysis must reference the same VisionResult")

        for result in self.analysis_results_by_id.values():
            if result.source_vision_cache_key not in self.vision_results_by_cache_key:
                raise ValueError("analysis result must reference a cached VisionResult")

        if not self.stale_report_ids.issubset(self.report_results_by_id):
            raise ValueError("stale_report_ids must reference stored ReportResults")

        if self.current_defect_id is not None:
            if self.current_image is None:
                raise ValueError("current_defect_id requires current_image")
            current_result = self.vision_results_by_cache_key.get(self.current_image.cache_key)
            if current_result is None:
                raise ValueError("current_defect_id requires a cached result for current_image")
            if self.current_defect_id not in {defect.defect_id for defect in current_result.defects}:
                raise ValueError("current_defect_id must belong to the current VisionResult")

        if self.current_analysis_id is not None:
            analysis = self.analysis_results_by_id.get(self.current_analysis_id)
            if analysis is None:
                raise ValueError("current_analysis_id must reference a stored AnalysisResult")
            if self.current_image is None or analysis.source_vision_cache_key != self.current_image.cache_key:
                raise ValueError("current_analysis_id must belong to the current VisionResult")

        if self.current_report_id is not None:
            report = self.report_results_by_id.get(self.current_report_id)
            if report is None:
                raise ValueError("current_report_id must reference a stored ReportResult")
            if self.current_report_id in self.stale_report_ids:
                raise ValueError("current_report_id cannot reference a stale ReportResult")
            if self.current_image is None or report.source_vision_cache_key != self.current_image.cache_key:
                raise ValueError("current_report_id must belong to the current VisionResult")
            if self.current_analysis_id is not None and self.current_analysis_id not in report.source_analysis_ids:
                raise ValueError("current_report_id must use the current AnalysisResult")
        return self

    @staticmethod
    def vision_cache_key(image_hash: str, pipeline_fingerprint: str) -> str:
        return f"{image_hash}:{pipeline_fingerprint}"

    def has_vision_result(self, image_hash: str, pipeline_fingerprint: str) -> bool:
        """Return whether this exact image and pipeline version is cached."""

        return self.vision_cache_key(image_hash, pipeline_fingerprint) in self.vision_results_by_cache_key

    def get_vision_result(
        self, image_hash: str, pipeline_fingerprint: str
    ) -> VisionResult | None:
        """Return the exact cached result without falling back to another version."""

        return self.vision_results_by_cache_key.get(
            self.vision_cache_key(image_hash, pipeline_fingerprint)
        )

    def set_vision_result(self, result: VisionResult, image_path: str | Path) -> None:
        """Cache a validated success and make it current as one state transition."""

        validated_result = VisionResult.model_validate(result.model_dump(mode="python"))
        results = dict(self.vision_results_by_cache_key)
        results[validated_result.cache_key] = validated_result
        current_image = CurrentImage(
            image_id=validated_result.image_id,
            image_hash=validated_result.image_hash,
            image_path=Path(image_path),
            pipeline_fingerprint=validated_result.metadata.pipeline_fingerprint,
        )
        self._commit(
            vision_results_by_cache_key=results,
            current_image=current_image,
            current_defect_id=None,
            current_analysis_id=None,
            current_report_id=None,
        )

    def activate_vision_result(
        self,
        image_hash: str,
        pipeline_fingerprint: str,
        image_path: str | Path,
    ) -> VisionResult:
        """Activate a hit, clearing derived pointers only when identity changes."""

        result = self.get_vision_result(image_hash, pipeline_fingerprint)
        if result is None:
            raise KeyError("VisionResult is not cached for this image and pipeline fingerprint.")
        current_image = CurrentImage(
            image_id=result.image_id,
            image_hash=result.image_hash,
            image_path=Path(image_path),
            pipeline_fingerprint=result.metadata.pipeline_fingerprint,
        )
        if self.current_image is not None and self.current_image.cache_key == result.cache_key:
            self._commit(current_image=current_image)
        else:
            self._commit(
                current_image=current_image,
                current_defect_id=None,
                current_analysis_id=None,
                current_report_id=None,
            )
        return result

    def set_current_defect(self, defect_id: str | None) -> None:
        """Set an explicit target only when it belongs to the current result."""

        self._commit(current_defect_id=defect_id)

    def set_analysis_result(self, result: AnalysisResult) -> None:
        """Store an analysis and invalidate reports derived before it."""

        validated_result = AnalysisResult.model_validate(result.model_dump(mode="python"))
        analyses = dict(self.analysis_results_by_id)
        analyses[validated_result.analysis_id] = validated_result
        stale_reports = set(self.stale_report_ids)
        stale_reports.update(
            report_id
            for report_id, report in self.report_results_by_id.items()
            if report.source_vision_cache_key == validated_result.source_vision_cache_key
        )
        is_current = (
            self.current_image is not None
            and validated_result.source_vision_cache_key == self.current_image.cache_key
        )
        self._commit(
            analysis_results_by_id=analyses,
            stale_report_ids=frozenset(stale_reports),
            current_analysis_id=validated_result.analysis_id if is_current else self.current_analysis_id,
            current_report_id=None if is_current else self.current_report_id,
        )

    def set_report_result(self, result: ReportResult) -> None:
        """Store a report with provenance and make it current when applicable."""

        validated_result = ReportResult.model_validate(result.model_dump(mode="python"))
        reports = dict(self.report_results_by_id)
        reports[validated_result.report_id] = validated_result
        stale_reports = set(self.stale_report_ids)
        is_current = (
            self.current_image is not None
            and validated_result.source_vision_cache_key == self.current_image.cache_key
            and (
                self.current_analysis_id is None
                or self.current_analysis_id in validated_result.source_analysis_ids
            )
        )
        if is_current:
            stale_reports.discard(validated_result.report_id)
        elif (
            self.current_image is not None
            and validated_result.source_vision_cache_key == self.current_image.cache_key
        ):
            stale_reports.add(validated_result.report_id)
        self._commit(
            report_results_by_id=reports,
            stale_report_ids=frozenset(stale_reports),
            current_report_id=validated_result.report_id if is_current else self.current_report_id,
        )

    def get_current_vision_result(self) -> VisionResult | None:
        if self.current_image is None:
            return None
        return self.vision_results_by_cache_key.get(self.current_image.cache_key)

    def get_current_analysis_result(self) -> AnalysisResult | None:
        if self.current_analysis_id is None:
            return None
        return self.analysis_results_by_id[self.current_analysis_id]

    def get_current_report_result(self) -> ReportResult | None:
        if self.current_report_id is None:
            return None
        return self.report_results_by_id[self.current_report_id]

    def append_conversation(self, user_content: str, assistant_content: str) -> None:
        """Append one completed turn while retaining only bounded session context."""

        messages = (
            *self.conversation_context.recent_messages,
            ConversationMessage(role="user", content=user_content),
            ConversationMessage(role="assistant", content=assistant_content),
        )[-20:]
        self._commit(
            conversation_context=ConversationContext(
                summary=self.conversation_context.summary,
                recent_messages=messages,
            )
        )

    def _commit(self, **updates: object) -> None:
        """Validate the complete next state before applying any field update."""

        values = {name: getattr(self, name) for name in type(self).model_fields}
        values.update(updates)
        candidate = type(self).model_validate(values)
        for name in updates:
            object.__setattr__(self, name, getattr(candidate, name))
