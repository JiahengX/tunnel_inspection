from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from inspection_agent.artifact_policy import ArtifactPolicy
from inspection_agent.schemas.common import ArtifactReference, ToolErrorEnvelope
from inspection_agent.schemas.vision import (
    ImageQualityThresholds,
    VisionRequest,
    VisionResult,
)
from inspection_agent.tools.vision_adapter import (
    DEFAULT_IMAGE_QUALITY_THRESHOLDS,
    VisionToolAdapter,
    assess_image_quality,
)
from pipelines.vision.pipeline.schemas import Segmentation, SegmentationResult


def _thresholds(**overrides) -> ImageQualityThresholds:
    values = {
        "min_width_px": 1,
        "min_height_px": 1,
        "min_blur_variance": 0.0,
        "dark_pixel_threshold": 0.1,
        "bright_pixel_threshold": 0.9,
        "max_dark_pixel_ratio": 1.0,
        "max_bright_pixel_ratio": 1.0,
    }
    values.update(overrides)
    return ImageQualityThresholds(**values)


class FakePipeline:
    def __init__(self, output_dir: Path, result=None, exception=None) -> None:
        self.output_dir = output_dir
        self.save_masks = True
        self.result = result
        self.exception = exception
        self.calls: list[Path] = []

    def process_image(self, image_path):
        self.calls.append(Path(image_path))
        if self.exception:
            raise self.exception
        return self.result


@pytest.fixture
def vision_input(tmp_path):
    artifact_root = tmp_path / "artifacts"
    upload_root = artifact_root / "uploads"
    upload_root.mkdir(parents=True)
    image_path = upload_root / "image.jpg"
    image_path.write_bytes(b"phase-2-image")
    image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    policy = ArtifactPolicy(
        artifact_root=artifact_root,
        allowed_image_roots=(upload_root,),
    )
    request = VisionRequest(
        image_reference=ArtifactReference(
            artifact_id="input-image",
            relative_path="uploads/image.jpg",
            media_type="image/jpeg",
        ),
        expected_image_sha256=image_hash,
    )
    return artifact_root, image_path, image_hash, policy, request


def _successful_pipeline_result(image_path: Path) -> SegmentationResult:
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True
    return SegmentationResult(
        image_id="image",
        image_path=image_path,
        image_shape=(4, 4),
        segments=[
            Segmentation(
                box_xyxy=np.array([0.0, 0.0, 3.0, 3.0], dtype=np.float32),
                class_id=0,
                class_name="crack",
                detection_confidence=0.9,
                mask=mask,
                sam_predicted_iou=0.8,
            )
        ],
        timing={"yolo_inference_ms": 2.5, "num_detections": 1.0},
    )


def test_adapter_returns_complete_json_safe_vision_result(vision_input) -> None:
    artifact_root, image_path, image_hash, policy, request = vision_input
    pipeline = FakePipeline(
        artifact_root / "vision",
        result=_successful_pipeline_result(image_path),
    )
    adapter = VisionToolAdapter(
        pipeline=pipeline,
        artifact_policy=policy,
        pipeline_fingerprint="test-pipeline-v1",
        quality_thresholds=_thresholds(),
        image_reader=lambda _: np.full((4, 4, 3), 127, dtype=np.uint8),
    )

    result = adapter(request)

    assert isinstance(result, VisionResult)
    assert pipeline.calls == [image_path]
    assert result.image_hash == image_hash
    assert result.statistics.total_defects == 1
    assert result.statistics.counts_by_class == {"crack": 1}
    assert result.statistics.total_area_px == 4
    assert result.statistics.covered_area_ratio == pytest.approx(0.25)
    assert result.defects[0].area_px == 4
    assert result.defects[0].area_ratio == pytest.approx(0.25)
    assert result.defects[0].length_px is None
    assert result.defects[0].mask_reference.relative_path == (
        "vision/masks/image/instance_000_crack.png"
    )
    assert result.metadata.timing_ms == {"yolo_inference_ms": 2.5}
    assert result.metadata.image_quality_thresholds == _thresholds()
    assert result.warnings == ()
    assert VisionResult.model_validate_json(result.model_dump_json()) == result
    assert "mm" not in result.model_dump_json()


def test_pipeline_error_result_becomes_failure_envelope(vision_input) -> None:
    artifact_root, image_path, _, policy, request = vision_input
    failed = SegmentationResult(
        image_id="image",
        image_path=image_path,
        image_shape=(0, 0),
        segments=[],
        error="SAM failed",
    )
    adapter = VisionToolAdapter(
        FakePipeline(artifact_root / "vision", result=failed),
        policy,
        "test-pipeline-v1",
        _thresholds(),
        lambda _: np.zeros((4, 4, 3), dtype=np.uint8),
    )

    result = adapter(request)

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "VISION_PIPELINE_FAILED"


def test_quality_warning_does_not_block_pipeline(vision_input) -> None:
    artifact_root, image_path, _, policy, request = vision_input
    pipeline = FakePipeline(
        artifact_root / "vision",
        result=_successful_pipeline_result(image_path),
    )
    adapter = VisionToolAdapter(
        pipeline,
        policy,
        "test-pipeline-v1",
        _thresholds(min_width_px=5),
        lambda _: np.full((4, 4, 3), 127, dtype=np.uint8),
    )

    result = adapter(request)

    assert isinstance(result, VisionResult)
    assert result.warnings == ("IMAGE_RESOLUTION_LOW",)
    assert pipeline.calls == [image_path]


def test_pipeline_exception_becomes_failure_envelope(vision_input) -> None:
    artifact_root, _, _, policy, request = vision_input
    adapter = VisionToolAdapter(
        FakePipeline(artifact_root / "vision", exception=RuntimeError("YOLO failed")),
        policy,
        "test-pipeline-v1",
        _thresholds(),
        lambda _: np.zeros((4, 4, 3), dtype=np.uint8),
    )

    result = adapter(request)

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "VISION_PIPELINE_FAILED"


def test_hash_mismatch_does_not_run_pipeline(vision_input) -> None:
    artifact_root, image_path, _, policy, request = vision_input
    pipeline = FakePipeline(
        artifact_root / "vision",
        result=_successful_pipeline_result(image_path),
    )
    adapter = VisionToolAdapter(
        pipeline,
        policy,
        "test-pipeline-v1",
        _thresholds(),
        lambda _: np.zeros((4, 4, 3), dtype=np.uint8),
    )
    request = request.model_copy(update={"expected_image_sha256": "0" * 64})

    result = adapter(request)

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "IMAGE_HASH_MISMATCH"
    assert pipeline.calls == []


def test_adapter_rejects_pipeline_output_outside_artifact_root(vision_input) -> None:
    _, image_path, _, policy, _ = vision_input

    with pytest.raises(ValueError, match="artifact_root"):
        VisionToolAdapter(
            FakePipeline(policy.artifact_root.parent / "outside", result=_successful_pipeline_result(image_path)),
            policy,
            "test-pipeline-v1",
        )


def test_invalid_mask_shape_becomes_result_error(vision_input) -> None:
    artifact_root, image_path, _, policy, request = vision_input
    pipeline_result = _successful_pipeline_result(image_path)
    pipeline_result.segments[0].mask = np.zeros((2, 2), dtype=bool)
    adapter = VisionToolAdapter(
        FakePipeline(artifact_root / "vision", result=pipeline_result),
        policy,
        "test-pipeline-v1",
        _thresholds(),
        lambda _: np.zeros((4, 4, 3), dtype=np.uint8),
    )

    result = adapter(request)

    assert isinstance(result, ToolErrorEnvelope)
    assert result.error.code == "VISION_RESULT_INVALID"


@pytest.mark.parametrize(
    "image,thresholds,expected_warning",
    [
        (
            np.full((4, 4, 3), 127, dtype=np.uint8),
            _thresholds(min_width_px=5),
            "IMAGE_RESOLUTION_LOW",
        ),
        (
            np.full((4, 4, 3), 127, dtype=np.uint8),
            _thresholds(min_blur_variance=0.001),
            "IMAGE_BLURRY",
        ),
        (
            np.zeros((4, 4, 3), dtype=np.uint8),
            _thresholds(max_dark_pixel_ratio=0.99),
            "IMAGE_UNDEREXPOSED",
        ),
        (
            np.full((4, 4, 3), 255, dtype=np.uint8),
            _thresholds(max_bright_pixel_ratio=0.99),
            "IMAGE_OVEREXPOSED",
        ),
    ],
)
def test_quality_warnings_are_deterministic(image, thresholds, expected_warning) -> None:
    _, warnings = assess_image_quality(image, thresholds)

    assert warnings == (expected_warning,)


def test_quality_threshold_boundaries_do_not_warn() -> None:
    metrics, warnings = assess_image_quality(
        np.zeros((4, 4, 3), dtype=np.uint8),
        _thresholds(
            min_width_px=4,
            min_height_px=4,
            min_blur_variance=0.0,
            max_dark_pixel_ratio=1.0,
        ),
    )

    assert metrics.width_px == 4
    assert metrics.height_px == 4
    assert metrics.blur_variance == 0.0
    assert warnings == ()


def test_quality_thresholds_load_from_pipeline_config() -> None:
    config_path = Path("pipelines/vision/configs/pipeline.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    thresholds = ImageQualityThresholds(**config["image_quality"])

    assert thresholds == DEFAULT_IMAGE_QUALITY_THRESHOLDS
