from datetime import datetime, timezone

import pytest

from inspection_agent.schemas.common import ArtifactReference
from inspection_agent.schemas.vision import (
    Defect,
    RelativePosition,
    VisionMetadata,
    VisionResult,
    VisionStatistics,
)


IMAGE_HASH = "a" * 64


@pytest.fixture
def artifact_reference() -> ArtifactReference:
    return ArtifactReference(
        artifact_id="image-1",
        relative_path="uploads/image-1.jpg",
        media_type="image/jpeg",
        sha256=IMAGE_HASH,
    )


@pytest.fixture
def vision_result() -> VisionResult:
    defect = Defect(
        defect_id="defect-001",
        class_name="Crack",
        bbox_xyxy_px=(10.0, 20.0, 40.0, 80.0),
        confidence=0.91,
        mask_reference=ArtifactReference(
            artifact_id="mask-1",
            relative_path="masks/image-1/defect-001.png",
            media_type="image/png",
        ),
        sam_predicted_iou=0.88,
        area_px=120,
        area_ratio=0.012,
        relative_position=RelativePosition(x_center_ratio=0.25, y_center_ratio=0.5),
    )
    return VisionResult(
        image_id="session-1-image-1",
        image_hash=IMAGE_HASH,
        defects=(defect,),
        statistics=VisionStatistics(
            total_defects=1,
            counts_by_class={"Crack": 1},
            total_area_px=120,
            covered_area_ratio=0.012,
        ),
        metadata=VisionMetadata(
            pipeline_fingerprint="yolo-a+sam-b+config-c",
            image_shape=(100, 200),
            generated_at=datetime.now(timezone.utc),
        ),
    )
