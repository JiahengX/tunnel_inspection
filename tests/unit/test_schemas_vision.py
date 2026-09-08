import pytest
from pydantic import ValidationError

from inspection_agent.schemas.vision import Defect, RelativePosition, VisionRequest, VisionResult


def test_vision_result_json_round_trip(vision_result: VisionResult) -> None:
    restored = VisionResult.model_validate_json(vision_result.model_dump_json())

    assert restored == vision_result
    assert restored.cache_key == f"{'a' * 64}:yolo-a+sam-b+config-c"
    assert restored.defects[0].length_px is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("bbox_xyxy_px", (40.0, 20.0, 10.0, 80.0)),
        ("bbox_xyxy_px", (10.0, 20.0, 40.0)),
        ("confidence", 1.01),
        ("confidence", -0.01),
        ("length_px", 30.0),
    ],
)
def test_defect_rejects_invalid_measurements(field: str, value: object) -> None:
    values = {
        "defect_id": "defect-1",
        "class_name": "Crack",
        "bbox_xyxy_px": (10.0, 20.0, 40.0, 80.0),
        "confidence": 0.9,
        "area_px": 100,
        "area_ratio": 0.01,
        "relative_position": RelativePosition(x_center_ratio=0.25, y_center_ratio=0.5),
    }
    values[field] = value

    with pytest.raises(ValidationError):
        Defect(**values)


def test_vision_result_requires_unique_defect_ids(vision_result: VisionResult) -> None:
    duplicate = vision_result.defects[0].model_copy(update={"class_name": "Water stain"})

    with pytest.raises(ValidationError, match="unique"):
        VisionResult.model_validate(
            {
                **vision_result.model_dump(),
                "defects": [vision_result.defects[0], duplicate],
                "statistics": {
                    **vision_result.statistics.model_dump(),
                    "total_defects": 2,
                },
            }
        )


def test_vision_request_is_minimal_and_versioned(artifact_reference) -> None:
    request = VisionRequest(
        image_reference=artifact_reference,
        expected_image_sha256="a" * 64,
    )

    assert request.schema_version == "1.0"
    assert set(request.model_dump()) == {
        "schema_version",
        "image_reference",
        "expected_image_sha256",
    }
