"""Deterministic execution guards beneath the LLM-driven inspection agent."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
import time
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from inspection_agent.agent.prompts import (
    AnalysisIntent,
    ReportIntent,
    TOOL_MODELS,
    VisionIntent,
)
from inspection_agent.agent.state import InspectionState
from inspection_agent.artifact_policy import ArtifactPolicy
from inspection_agent.schemas.analysis import AnalysisRequest, AnalysisResult
from inspection_agent.schemas.common import ArtifactReference, ToolError, ToolErrorEnvelope
from inspection_agent.schemas.report import ReportRequest, ReportResult
from inspection_agent.schemas.vision import VisionRequest, VisionResult


ToolName = Literal["vision_tool", "analysis_tool", "report_tool"]


class ToolGateway(Protocol):
    async def call_tool(self, name: str, request: dict[str, Any]) -> Any: ...


class RegisteredImage(BaseModel):
    """Host-validated image data never exposed as a local path to the model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    reference: ArtifactReference
    image_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class ToolExecution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str
    name: str
    success: bool
    cached: bool = False
    duration_ms: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    pipeline_timing_ms: dict[str, float] = Field(default_factory=dict)
    error: ToolError | None = None


class AgentRuntime:
    """Bind LLM intents to validated state and MCP requests."""

    def __init__(
        self,
        *,
        state: InspectionState,
        tools: ToolGateway,
        artifact_policy: ArtifactPolicy,
        pipeline_fingerprint: str,
    ) -> None:
        if not pipeline_fingerprint.strip():
            raise ValueError("pipeline_fingerprint cannot be empty.")
        self.state = state
        self.tools = tools
        self.artifact_policy = artifact_policy
        self.pipeline_fingerprint = pipeline_fingerprint
        self.turn_image: RegisteredImage | None = None

    def begin_turn(self, image_path: str | Path | None = None) -> None:
        """Register an optional attachment and activate an exact cache hit."""

        self.turn_image = None if image_path is None else self.register_image(image_path)
        if self.turn_image is not None and self.state.has_vision_result(
            self.turn_image.image_hash, self.pipeline_fingerprint
        ):
            cached = self.state.activate_vision_result(
                self.turn_image.image_hash,
                self.pipeline_fingerprint,
                self.turn_image.path,
            )
            if self.state.current_defect_id is None and len(cached.defects) == 1:
                self.state.set_current_defect(cached.defects[0].defect_id)

    def register_image(self, image_path: str | Path) -> RegisteredImage:
        """Validate and copy a user image into the controlled artifact namespace."""

        source = self.artifact_policy.validate_image_path(image_path)
        image_hash = _sha256_file(source)
        artifact_root = self.artifact_policy.artifact_root.expanduser().resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
        if source.is_relative_to(artifact_root):
            controlled = source
        else:
            relative = Path("uploads") / f"{image_hash}{source.suffix.lower()}"
            controlled = self.artifact_policy.resolve_artifact_reference(relative)
            controlled.parent.mkdir(parents=True, exist_ok=True)
            if not controlled.exists():
                with source.open("rb") as src, controlled.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            if _sha256_file(controlled) != image_hash:
                raise ValueError("Controlled attachment hash does not match its source.")
        relative_path = controlled.relative_to(artifact_root).as_posix()
        return RegisteredImage(
            path=controlled,
            image_hash=image_hash,
            reference=ArtifactReference(
                artifact_id=f"image-{image_hash[:16]}",
                relative_path=relative_path,
                media_type=mimetypes.guess_type(controlled.name)[0] or "application/octet-stream",
                sha256=image_hash,
            ),
        )

    def state_projection(self) -> dict[str, Any]:
        """Expose only current, task-relevant structured facts and no local paths."""

        vision = self._current_turn_vision()
        projection: dict[str, Any] = {
            "session_id": self.state.session_id,
            "attachment": None,
            "location": None if self.state.location is None else self.state.location.model_dump(mode="json"),
            "current_defect_id": self.state.current_defect_id if vision is not None else None,
            "vision": None,
            "analysis": None,
            "report": None,
        }
        if self.turn_image is not None:
            projection["attachment"] = {
                "artifact_id": self.turn_image.reference.artifact_id,
                "image_hash": self.turn_image.image_hash,
                "has_vision_result": vision is not None,
            }
        elif self.state.current_image is not None:
            projection["attachment"] = {
                "artifact_id": self.state.current_image.image_id,
                "image_hash": self.state.current_image.image_hash,
                "has_vision_result": vision is not None,
            }
        if vision is None:
            return projection

        defects = [
            {
                "defect_id": defect.defect_id,
                "class_name": defect.class_name,
                "bbox_xyxy_px": defect.bbox_xyxy_px,
                "area_px": defect.area_px,
                "area_ratio": defect.area_ratio,
                "length_px": defect.length_px,
                "relative_position": defect.relative_position.model_dump(mode="json"),
            }
            for defect in vision.defects
        ]
        largest = max(vision.defects, key=lambda item: item.area_px, default=None)
        projection["vision"] = {
            "image_id": vision.image_id,
            "image_hash": vision.image_hash,
            "pipeline_fingerprint": vision.metadata.pipeline_fingerprint,
            "statistics": vision.statistics.model_dump(mode="json"),
            "defects": defects,
            "largest_defect_id_by_area_px": None if largest is None else largest.defect_id,
            "warnings": vision.warnings,
            "physical_calibration_available": False,
        }
        analysis = self.state.get_current_analysis_result()
        if analysis is not None and analysis.source_vision_cache_key == vision.cache_key:
            projection["analysis"] = analysis.model_dump(
                mode="json",
                include={
                    "analysis_id",
                    "target_defect_ids",
                    "summary",
                    "risk_level",
                    "reasoning_summary",
                    "maintenance_advice",
                    "reinspection_advice",
                    "references",
                    "assumptions",
                    "warnings",
                },
            )
        report = self.state.get_current_report_result()
        if report is not None and report.source_vision_cache_key == vision.cache_key:
            projection["report"] = {
                "report_id": report.report_id,
                "relative_path": report.markdown_path.relative_path,
                "source_analysis_ids": report.source_analysis_ids,
            }
        return projection

    def parse_intent(self, name: str, arguments_json: str) -> BaseModel | ToolErrorEnvelope:
        model = TOOL_MODELS.get(name)
        if model is None:
            return _error("UNKNOWN_TOOL", f"Unknown tool: {name}")
        try:
            arguments = json.loads(arguments_json)
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
            return model.model_validate(arguments)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return _error("INVALID_TOOL_ARGUMENTS", str(exc))

    async def execute(
        self,
        *,
        call_id: str,
        name: str,
        intent: BaseModel,
        user_prompt: str,
    ) -> tuple[ToolExecution, dict[str, Any]]:
        started_at = time.perf_counter()
        if name == "vision_tool" and isinstance(intent, VisionIntent):
            result, cached = await self._vision()
        elif name == "analysis_tool" and isinstance(intent, AnalysisIntent):
            result, cached = await self._analysis(intent, user_prompt), False
        elif name == "report_tool" and isinstance(intent, ReportIntent):
            result, cached = await self._report(intent), False
        else:
            result, cached = _error("INVALID_TOOL_ARGUMENTS", "Tool intent type does not match tool name."), False

        duration_ms = (time.perf_counter() - started_at) * 1000.0
        pipeline_timing_ms = (
            dict(result.metadata.timing_ms)
            if name == "vision_tool"
            and isinstance(result, VisionResult)
            and not cached
            else {}
        )

        if isinstance(result, ToolErrorEnvelope):
            execution = ToolExecution(
                call_id=call_id,
                name=name,
                success=False,
                cached=cached,
                duration_ms=duration_ms,
                pipeline_timing_ms=pipeline_timing_ms,
                error=result.error,
            )
            observation = {
                "ok": False,
                "error": result.error.model_dump(mode="json"),
                "duration_ms": duration_ms,
                "pipeline_timing_ms": pipeline_timing_ms,
                "state_facts": self.state_projection(),
            }
        else:
            execution = ToolExecution(
                call_id=call_id,
                name=name,
                success=True,
                cached=cached,
                duration_ms=duration_ms,
                pipeline_timing_ms=pipeline_timing_ms,
            )
            observation = {
                "ok": True,
                "tool": name,
                "cached": cached,
                "duration_ms": duration_ms,
                "pipeline_timing_ms": pipeline_timing_ms,
                "state_facts": self.state_projection(),
            }
        return execution, observation

    async def _vision(self) -> tuple[VisionResult | ToolErrorEnvelope, bool]:
        image = self.turn_image or self._registered_current_image()
        if image is None:
            return _error("IMAGE_REQUIRED", "No controlled current image is available."), False
        try:
            actual_hash = _sha256_file(image.path)
        except OSError as exc:
            return _error("IMAGE_READ_FAILED", str(exc)), False
        if actual_hash != image.image_hash:
            return _error("IMAGE_HASH_MISMATCH", "Image changed after attachment registration."), False
        cached = self.state.get_vision_result(actual_hash, self.pipeline_fingerprint)
        if cached is not None:
            self.state.activate_vision_result(actual_hash, self.pipeline_fingerprint, image.path)
            if self.state.current_defect_id is None and len(cached.defects) == 1:
                self.state.set_current_defect(cached.defects[0].defect_id)
            return cached, True

        request = VisionRequest(
            image_reference=image.reference,
            expected_image_sha256=actual_hash,
        )
        result = await self._call_success("vision_tool", request, VisionResult)
        if isinstance(result, ToolErrorEnvelope):
            return result, False
        if result.image_hash != actual_hash or result.metadata.pipeline_fingerprint != self.pipeline_fingerprint:
            return _error(
                "VISION_RESULT_IDENTITY_MISMATCH",
                "Vision result does not match the current image and pipeline fingerprint.",
            ), False
        self.state.set_vision_result(result, image.path)
        if len(result.defects) == 1:
            self.state.set_current_defect(result.defects[0].defect_id)
        return result, False

    async def _analysis(
        self, intent: AnalysisIntent, user_prompt: str
    ) -> AnalysisResult | ToolErrorEnvelope:
        vision = self._current_turn_vision()
        if vision is None:
            return _error("VISION_REQUIRED", "Current image has no valid VisionResult.")
        targets_or_error = self._resolve_targets(intent, vision)
        if isinstance(targets_or_error, ToolErrorEnvelope):
            return targets_or_error
        request = AnalysisRequest(
            vision_result=vision,
            user_question=user_prompt,
            target_defect_ids=targets_or_error,
            location=self.state.location,
            original_image_reference=(None if self.turn_image is None else self.turn_image.reference),
        )
        result = await self._call_success("analysis_tool", request, AnalysisResult)
        if isinstance(result, ToolErrorEnvelope):
            return result
        if (
            result.source_vision_cache_key != vision.cache_key
            or result.target_defect_ids != request.target_defect_ids
            or result.user_question != request.user_question
        ):
            return _error("ANALYSIS_RESULT_PROVENANCE_MISMATCH", "Analysis result does not match its request.")
        self.state.set_analysis_result(result)
        if len(targets_or_error) == 1:
            self.state.set_current_defect(targets_or_error[0])
        return result

    async def _report(self, intent: ReportIntent) -> ReportResult | ToolErrorEnvelope:
        vision = self._current_turn_vision()
        if vision is None:
            return _error("VISION_REQUIRED", "Current image has no valid VisionResult.")
        analysis = self.state.get_current_analysis_result()
        if analysis is not None and analysis.source_vision_cache_key != vision.cache_key:
            analysis = None
        if intent.require_risk_analysis and analysis is None:
            return _error("ANALYSIS_REQUIRED", "A current risk analysis is required before this report.")
        request = ReportRequest(
            vision_result=vision,
            analysis_result=analysis,
            location=self.state.location,
            user_requirements=intent.user_requirements,
            require_risk_analysis=intent.require_risk_analysis,
        )
        result = await self._call_success("report_tool", request, ReportResult)
        if isinstance(result, ToolErrorEnvelope):
            return result
        expected_analysis_ids = () if analysis is None else (analysis.analysis_id,)
        if (
            result.source_vision_cache_key != vision.cache_key
            or result.source_analysis_ids != expected_analysis_ids
        ):
            return _error("REPORT_RESULT_PROVENANCE_MISMATCH", "Report result does not match current sources.")
        self.state.set_report_result(result)
        return result

    async def _call_success(
        self,
        name: ToolName,
        request: BaseModel,
        success_model: type[VisionResult] | type[AnalysisResult] | type[ReportResult],
    ) -> VisionResult | AnalysisResult | ReportResult | ToolErrorEnvelope:
        try:
            raw = await self.tools.call_tool(name, request.model_dump(mode="json"))
        except Exception as exc:
            return _error("TOOL_CALL_FAILED", str(exc), retryable=True)
        if isinstance(raw, ToolErrorEnvelope):
            return raw
        if isinstance(raw, BaseModel):
            raw = raw.model_dump(mode="json")
        if isinstance(raw, dict) and raw.get("ok") is False:
            try:
                return ToolErrorEnvelope.model_validate(raw)
            except ValidationError as exc:
                return _error("INVALID_TOOL_RESULT", str(exc))
        try:
            return success_model.model_validate(raw)
        except ValidationError as exc:
            return _error("INVALID_TOOL_RESULT", str(exc))

    def _resolve_targets(
        self, intent: AnalysisIntent, vision: VisionResult
    ) -> tuple[str, ...] | ToolErrorEnvelope:
        available = {item.defect_id for item in vision.defects}
        supplied = tuple(intent.target_defect_ids)
        if len(supplied) != len(set(supplied)) or set(supplied) - available:
            return _error("INVALID_DEFECT_REFERENCE", "Selected defect IDs must be unique and current.")
        if intent.scope == "all":
            if supplied:
                return _error("INVALID_DEFECT_REFERENCE", "scope=all cannot include selected IDs.")
            return tuple(item.defect_id for item in vision.defects)
        if intent.scope == "selected":
            if not supplied:
                return _error("AMBIGUOUS_DEFECT_REFERENCE", "scope=selected requires defect IDs.")
            return supplied
        if supplied:
            return _error("INVALID_DEFECT_REFERENCE", "scope=current cannot include selected IDs.")
        if self.state.current_defect_id is not None:
            return (self.state.current_defect_id,)
        if len(vision.defects) == 1:
            return (vision.defects[0].defect_id,)
        return _error("AMBIGUOUS_DEFECT_REFERENCE", "No unique current defect is available.")

    def _current_turn_vision(self) -> VisionResult | None:
        if self.turn_image is not None:
            return self.state.get_vision_result(self.turn_image.image_hash, self.pipeline_fingerprint)
        return self.state.get_current_vision_result()

    def _registered_current_image(self) -> RegisteredImage | None:
        current = self.state.current_image
        if current is None:
            return None
        try:
            path = self.artifact_policy.validate_image_path(current.image_path)
        except (OSError, ValueError):
            return None
        artifact_root = self.artifact_policy.artifact_root.expanduser().resolve()
        if not path.is_relative_to(artifact_root):
            return None
        return RegisteredImage(
            path=path,
            image_hash=current.image_hash,
            reference=ArtifactReference(
                artifact_id=current.image_id,
                relative_path=path.relative_to(artifact_root).as_posix(),
                media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                sha256=current.image_hash,
            ),
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error(code: str, message: str, *, retryable: bool = False) -> ToolErrorEnvelope:
    return ToolErrorEnvelope(
        error=ToolError(code=code, message=message[:2048], retryable=retryable)
    )
