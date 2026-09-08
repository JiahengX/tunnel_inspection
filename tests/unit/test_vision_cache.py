from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from inspection_agent.agent.state import InspectionState
from inspection_agent.agent.vision_cache import VisionResultCacheCoordinator
from inspection_agent.schemas.analysis import AnalysisResult
from inspection_agent.schemas.common import ArtifactReference, ToolError, ToolErrorEnvelope
from inspection_agent.schemas.report import ReportResult
from inspection_agent.schemas.vision import VisionRequest, VisionResult


def _write_image(path: Path, content: bytes) -> str:
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _result(
    template: VisionResult,
    image_hash: str,
    pipeline_fingerprint: str,
    image_id: str,
) -> VisionResult:
    metadata = template.metadata.model_copy(
        update={"pipeline_fingerprint": pipeline_fingerprint}
    )
    return VisionResult.model_validate(
        {
            **template.model_dump(mode="python"),
            "image_id": image_id,
            "image_hash": image_hash,
            "metadata": metadata,
        }
    )


def _request(image_hash: str, name: str) -> VisionRequest:
    return VisionRequest(
        image_reference=ArtifactReference(
            artifact_id=name,
            relative_path=f"uploads/{name}.jpg",
            media_type="image/jpeg",
        ),
        expected_image_sha256=image_hash,
    )


class SpyVisionTool:
    def __init__(self, results) -> None:
        self.results = list(results)
        self.call_count = 0

    def __call__(self, request):
        result = self.results[self.call_count]
        self.call_count += 1
        return result


def test_same_image_and_pipeline_calls_vision_tool_once(tmp_path, vision_result) -> None:
    image_path = tmp_path / "a.jpg"
    image_hash = _write_image(image_path, b"image-a")
    result = _result(vision_result, image_hash, "pipeline-v1", "image-a")
    tool = SpyVisionTool([result])
    state = InspectionState(session_id="session-1")
    coordinator = VisionResultCacheCoordinator()
    request = _request(image_hash, "image-a")

    first = coordinator.get_or_run(state, request, image_path, "pipeline-v1", tool)
    second = coordinator.get_or_run(state, request, image_path, "pipeline-v1", tool)

    assert first == result
    assert second == result
    assert tool.call_count == 1
    assert state.has_vision_result(image_hash, "pipeline-v1")
    assert state.get_vision_result(image_hash, "pipeline-v1") == result


def test_different_image_hash_runs_tool_and_updates_current_image(tmp_path, vision_result) -> None:
    path_a = tmp_path / "a.jpg"
    path_b = tmp_path / "b.jpg"
    hash_a = _write_image(path_a, b"image-a")
    hash_b = _write_image(path_b, b"image-b")
    result_a = _result(vision_result, hash_a, "pipeline-v1", "image-a")
    result_b = _result(vision_result, hash_b, "pipeline-v1", "image-b")
    tool = SpyVisionTool([result_a, result_b])
    state = InspectionState(session_id="session-1")
    coordinator = VisionResultCacheCoordinator()

    coordinator.get_or_run(state, _request(hash_a, "image-a"), path_a, "pipeline-v1", tool)
    state.set_current_defect("defect-001")
    coordinator.get_or_run(state, _request(hash_b, "image-b"), path_b, "pipeline-v1", tool)

    assert tool.call_count == 2
    assert state.current_image.image_hash == hash_b
    assert state.current_image.image_path == path_b
    assert state.current_defect_id is None
    assert state.get_current_vision_result() == result_b
    assert state.get_vision_result(hash_a, "pipeline-v1") == result_a
    assert state.get_vision_result(hash_b, "pipeline-v1") == result_b


def test_same_cache_hit_preserves_current_defect(tmp_path, vision_result) -> None:
    image_path = tmp_path / "a.jpg"
    image_hash = _write_image(image_path, b"image-a")
    result = _result(vision_result, image_hash, "pipeline-v1", "image-a")
    tool = SpyVisionTool([result])
    state = InspectionState(session_id="session-1")
    coordinator = VisionResultCacheCoordinator()
    request = _request(image_hash, "image-a")

    coordinator.get_or_run(state, request, image_path, "pipeline-v1", tool)
    state.set_current_defect("defect-001")
    coordinator.get_or_run(state, request, image_path, "pipeline-v1", tool)

    assert state.current_defect_id == "defect-001"
    assert tool.call_count == 1


def test_same_image_with_new_pipeline_fingerprint_runs_again(tmp_path, vision_result) -> None:
    image_path = tmp_path / "a.jpg"
    image_hash = _write_image(image_path, b"image-a")
    result_v1 = _result(vision_result, image_hash, "pipeline-v1", "image-a")
    result_v2 = _result(vision_result, image_hash, "pipeline-v2", "image-a")
    tool = SpyVisionTool([result_v1, result_v2])
    state = InspectionState(session_id="session-1")
    coordinator = VisionResultCacheCoordinator()
    request = _request(image_hash, "image-a")

    coordinator.get_or_run(state, request, image_path, "pipeline-v1", tool)
    coordinator.get_or_run(state, request, image_path, "pipeline-v2", tool)

    assert tool.call_count == 2
    assert len(state.vision_results_by_cache_key) == 2
    assert state.current_image.pipeline_fingerprint == "pipeline-v2"


def test_failure_result_is_not_cached(tmp_path) -> None:
    image_path = tmp_path / "a.jpg"
    image_hash = _write_image(image_path, b"image-a")
    failure = ToolErrorEnvelope(
        error=ToolError(code="VISION_PIPELINE_FAILED", message="failed")
    )
    tool = SpyVisionTool([failure, failure])
    state = InspectionState(session_id="session-1")

    result = VisionResultCacheCoordinator().get_or_run(
        state,
        _request(image_hash, "image-a"),
        image_path,
        "pipeline-v1",
        tool,
    )

    assert result == failure
    second = VisionResultCacheCoordinator().get_or_run(
        state,
        _request(image_hash, "image-a"),
        image_path,
        "pipeline-v1",
        tool,
    )
    assert second == failure
    assert tool.call_count == 2
    assert state.vision_results_by_cache_key == {}
    assert state.current_image is None


def test_state_rejects_failure_envelope_without_partial_cache_update() -> None:
    state = InspectionState(session_id="session-1")
    failure = ToolErrorEnvelope(
        error=ToolError(code="VISION_PIPELINE_FAILED", message="failed")
    )

    with pytest.raises(ValidationError):
        state.set_vision_result(failure, "/internal/image.jpg")  # type: ignore[arg-type]

    assert state.vision_results_by_cache_key == {}
    assert state.current_image is None


def test_switching_back_to_cached_image_restores_without_tool_call(tmp_path, vision_result) -> None:
    path_a = tmp_path / "a.jpg"
    path_b = tmp_path / "b.jpg"
    hash_a = _write_image(path_a, b"image-a")
    hash_b = _write_image(path_b, b"image-b")
    result_a = _result(vision_result, hash_a, "pipeline-v1", "image-a")
    result_b = _result(vision_result, hash_b, "pipeline-v1", "image-b")
    tool = SpyVisionTool([result_a, result_b])
    state = InspectionState(session_id="session-1")
    coordinator = VisionResultCacheCoordinator()

    coordinator.get_or_run(state, _request(hash_a, "image-a"), path_a, "pipeline-v1", tool)
    coordinator.get_or_run(state, _request(hash_b, "image-b"), path_b, "pipeline-v1", tool)
    restored = coordinator.get_or_run(
        state, _request(hash_a, "image-a"), path_a, "pipeline-v1", tool
    )

    assert restored == result_a
    assert tool.call_count == 2
    assert state.current_image.image_hash == hash_a


def test_tool_identity_mismatch_is_not_cached(tmp_path, vision_result) -> None:
    image_path = tmp_path / "a.jpg"
    image_hash = _write_image(image_path, b"image-a")
    wrong_result = _result(vision_result, "f" * 64, "pipeline-v1", "wrong")
    state = InspectionState(session_id="session-1")

    result = VisionResultCacheCoordinator().get_or_run(
        state,
        _request(image_hash, "image-a"),
        image_path,
        "pipeline-v1",
        SpyVisionTool([wrong_result]),
    )

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "VISION_RESULT_IDENTITY_MISMATCH"
    assert state.vision_results_by_cache_key == {}


def _analysis(analysis_id: str, vision: VisionResult) -> AnalysisResult:
    return AnalysisResult(
        analysis_id=analysis_id,
        source_vision_cache_key=vision.cache_key,
        target_defect_ids=(vision.defects[0].defect_id,),
        user_question="What is the risk?",
        summary="A defect was detected.",
        reasoning_summary="Based on the current vision result.",
        generated_at=datetime.now(timezone.utc),
    )


def _report(report_id: str, vision: VisionResult, analysis_id: str) -> ReportResult:
    return ReportResult(
        report_id=report_id,
        markdown_path=ArtifactReference(
            artifact_id=report_id,
            relative_path=f"reports/{report_id}.md",
            media_type="text/markdown",
        ),
        markdown_content="# Inspection report",
        source_vision_cache_key=vision.cache_key,
        source_analysis_ids=(analysis_id,),
        generated_at=datetime.now(timezone.utc),
    )


def test_new_analysis_marks_old_report_stale(vision_result) -> None:
    state = InspectionState(session_id="session-1")
    state.set_vision_result(vision_result, "/internal/image.jpg")
    first_analysis = _analysis("analysis-1", vision_result)
    state.set_analysis_result(first_analysis)
    report = _report("report-1", vision_result, first_analysis.analysis_id)
    state.set_report_result(report)

    state.set_analysis_result(_analysis("analysis-2", vision_result))

    assert state.current_analysis_id == "analysis-2"
    assert state.current_report_id is None
    assert "report-1" in state.stale_report_ids
    assert state.report_results_by_id["report-1"] == report
    assert InspectionState.model_validate_json(state.model_dump_json()) == state


def test_switching_vision_version_clears_derived_pointers_and_defect(vision_result) -> None:
    state = InspectionState(session_id="session-1")
    state.set_vision_result(vision_result, "/internal/image.jpg")
    state.set_current_defect("defect-001")
    analysis = _analysis("analysis-1", vision_result)
    state.set_analysis_result(analysis)
    state.set_report_result(_report("report-1", vision_result, analysis.analysis_id))
    new_result = _result(
        vision_result,
        vision_result.image_hash,
        "pipeline-v2",
        vision_result.image_id,
    )

    state.set_vision_result(new_result, "/internal/image.jpg")

    assert state.current_defect_id is None
    assert state.current_analysis_id is None
    assert state.current_report_id is None
    assert "analysis-1" in state.analysis_results_by_id
    assert "report-1" in state.report_results_by_id


def test_same_defect_id_may_exist_in_different_vision_results(vision_result) -> None:
    other = _result(vision_result, "b" * 64, "pipeline-v1", "image-b")
    state = InspectionState(session_id="session-1")

    state.set_vision_result(vision_result, "/internal/a.jpg")
    state.set_current_defect("defect-001")
    state.set_vision_result(other, "/internal/b.jpg")

    assert len(state.vision_results_by_cache_key) == 2
    assert vision_result.defects[0].defect_id == other.defects[0].defect_id
    assert state.current_defect_id is None


def test_invalid_current_defect_does_not_partially_update_state(vision_result) -> None:
    state = InspectionState(session_id="session-1")
    state.set_vision_result(vision_result, "/internal/image.jpg")

    with pytest.raises(ValueError, match="must belong"):
        state.set_current_defect("missing-defect")

    assert state.current_defect_id is None
