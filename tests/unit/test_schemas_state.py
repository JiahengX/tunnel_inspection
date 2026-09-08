from pathlib import Path

import pytest
from pydantic import ValidationError

from inspection_agent.agent.state import ConversationContext, CurrentImage, InspectionState
from inspection_agent.schemas.vision import VisionResult


def test_inspection_state_allows_empty_optional_fields() -> None:
    state = InspectionState(session_id="session-1")

    assert state.current_image is None
    assert state.current_defect_id is None
    assert state.current_analysis_id is None
    assert state.current_report_id is None
    assert state.vision_results_by_cache_key == {}
    assert state.conversation_context == ConversationContext()


def test_inspection_state_json_round_trip_with_current_defect(vision_result: VisionResult) -> None:
    current_image = CurrentImage(
        image_id=vision_result.image_id,
        image_hash=vision_result.image_hash,
        image_path=Path("/internal/session-1/image.jpg"),
        pipeline_fingerprint=vision_result.metadata.pipeline_fingerprint,
    )
    state = InspectionState(
        session_id="session-1",
        current_image=current_image,
        current_defect_id="defect-001",
        vision_results_by_cache_key={vision_result.cache_key: vision_result},
    )

    assert InspectionState.model_validate_json(state.model_dump_json()) == state


def test_current_defect_must_belong_to_current_vision_result(vision_result: VisionResult) -> None:
    current_image = CurrentImage(
        image_id=vision_result.image_id,
        image_hash=vision_result.image_hash,
        image_path=Path("/internal/session-1/image.jpg"),
        pipeline_fingerprint=vision_result.metadata.pipeline_fingerprint,
    )

    with pytest.raises(ValidationError, match="must belong"):
        InspectionState(
            session_id="session-1",
            current_image=current_image,
            current_defect_id="defect-999",
            vision_results_by_cache_key={vision_result.cache_key: vision_result},
        )


def test_state_rejects_mismatched_cache_map_key(vision_result: VisionResult) -> None:
    with pytest.raises(ValidationError, match="map key"):
        InspectionState(
            session_id="session-1",
            vision_results_by_cache_key={"wrong:key": vision_result},
        )
