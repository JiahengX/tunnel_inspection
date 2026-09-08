"""Thin adapter from the existing YOLO + SAM pipeline to Agent contracts."""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from inspection_agent.artifact_policy import ArtifactPolicy
from inspection_agent.schemas.common import ArtifactReference, ToolError, ToolErrorEnvelope
from inspection_agent.schemas.vision import (
    Defect,
    ImageQualityMetrics,
    ImageQualityThresholds,
    RelativePosition,
    VisionMetadata,
    VisionRequest,
    VisionResult,
    VisionStatistics,
)
from pipelines.vision.pipeline.schemas import SegmentationResult
from pipelines.vision.utils.artifact_names import sanitize_name


DEFAULT_IMAGE_QUALITY_THRESHOLDS = ImageQualityThresholds(
    min_width_px=640,
    min_height_px=480,
    min_blur_variance=0.01,
    dark_pixel_threshold=0.10,
    bright_pixel_threshold=0.90,
    max_dark_pixel_ratio=0.60,
    max_bright_pixel_ratio=0.60,
)


class VisionPipelineLike(Protocol):
    """The small part of VisionPipeline used by this adapter."""

    output_dir: Path
    save_masks: bool

    def process_image(self, image_path: str | Path) -> SegmentationResult: ...


ImageReader = Callable[[str | Path], np.ndarray]


def _default_image_reader(image_path: str | Path) -> np.ndarray:
    # Keep OpenCV outside the lightweight Agent import path.
    from pipelines.vision.utils.image_utils import read_rgb

    return read_rgb(image_path)


def assess_image_quality(
    image_rgb: np.ndarray,
    thresholds: ImageQualityThresholds = DEFAULT_IMAGE_QUALITY_THRESHOLDS,
) -> tuple[ImageQualityMetrics, tuple[str, ...]]:
    """Return deterministic quality metrics and non-blocking warnings."""

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3).")

    height, width = image_rgb.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("Image dimensions must be non-zero.")

    normalized = image_rgb.astype(np.float32) / 255.0
    gray = (
        normalized[..., 0] * 0.299
        + normalized[..., 1] * 0.587
        + normalized[..., 2] * 0.114
    )
    if height >= 3 and width >= 3:
        laplacian = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        blur_variance = float(np.var(laplacian))
    else:
        blur_variance = 0.0

    metrics = ImageQualityMetrics(
        width_px=width,
        height_px=height,
        blur_variance=blur_variance,
        mean_brightness=float(np.mean(gray)),
        dark_pixel_ratio=float(np.mean(gray <= thresholds.dark_pixel_threshold)),
        bright_pixel_ratio=float(np.mean(gray >= thresholds.bright_pixel_threshold)),
    )

    warnings: list[str] = []
    if width < thresholds.min_width_px or height < thresholds.min_height_px:
        warnings.append("IMAGE_RESOLUTION_LOW")
    if metrics.blur_variance < thresholds.min_blur_variance:
        warnings.append("IMAGE_BLURRY")
    if metrics.dark_pixel_ratio > thresholds.max_dark_pixel_ratio:
        warnings.append("IMAGE_UNDEREXPOSED")
    if metrics.bright_pixel_ratio > thresholds.max_bright_pixel_ratio:
        warnings.append("IMAGE_OVEREXPOSED")
    return metrics, tuple(warnings)


class VisionToolAdapter:
    """Expose one existing VisionPipeline as the stable callable Vision Tool."""

    def __init__(
        self,
        pipeline: VisionPipelineLike,
        artifact_policy: ArtifactPolicy,
        pipeline_fingerprint: str,
        quality_thresholds: ImageQualityThresholds = DEFAULT_IMAGE_QUALITY_THRESHOLDS,
        image_reader: ImageReader = _default_image_reader,
    ) -> None:
        self.pipeline = pipeline
        self.artifact_policy = artifact_policy
        self.pipeline_fingerprint = pipeline_fingerprint
        self.quality_thresholds = quality_thresholds
        self.image_reader = image_reader

        artifact_root = artifact_policy.artifact_root.expanduser().resolve()
        output_dir = Path(pipeline.output_dir).expanduser().resolve()
        if not output_dir.is_relative_to(artifact_root):
            raise ValueError("Vision output_dir must be inside artifact_root.")

    def __call__(self, request: VisionRequest) -> VisionResult | ToolErrorEnvelope:
        try:
            candidate = self.artifact_policy.resolve_artifact_reference(
                request.image_reference.relative_path
            )
            image_path = self.artifact_policy.validate_image_path(candidate)
        except FileNotFoundError as exc:
            return _error("IMAGE_NOT_FOUND", str(exc))
        except (OSError, ValueError) as exc:
            return _error("INVALID_IMAGE_REFERENCE", str(exc))

        try:
            image_hash = _sha256_file(image_path)
        except OSError as exc:
            return _error("IMAGE_READ_FAILED", str(exc))
        if image_hash != request.expected_image_sha256:
            return _error(
                "IMAGE_HASH_MISMATCH",
                "Image content does not match expected_image_sha256.",
                details={"actual_sha256": image_hash},
            )

        try:
            image_rgb = self.image_reader(image_path)
            quality_metrics, warnings = assess_image_quality(
                image_rgb, self.quality_thresholds
            )
        except Exception as exc:
            return _error("IMAGE_READ_FAILED", str(exc))

        try:
            pipeline_result = self.pipeline.process_image(image_path)
        except Exception as exc:
            return _error("VISION_PIPELINE_FAILED", str(exc), retryable=True)

        if pipeline_result.error:
            return _error(
                "VISION_PIPELINE_FAILED",
                pipeline_result.error,
                retryable=True,
            )

        try:
            return self._to_vision_result(
                pipeline_result,
                image_hash=image_hash,
                quality_metrics=quality_metrics,
                warnings=warnings,
            )
        except Exception as exc:
            return _error("VISION_RESULT_INVALID", str(exc))

    def _to_vision_result(
        self,
        result: SegmentationResult,
        image_hash: str,
        quality_metrics: ImageQualityMetrics,
        warnings: tuple[str, ...],
    ) -> VisionResult:
        height, width = result.image_shape
        image_area = height * width
        covered_mask = np.zeros((height, width), dtype=bool)
        defects: list[Defect] = []

        for index, segment in enumerate(result.segments):
            mask = np.asarray(segment.mask, dtype=bool)
            if mask.shape != (height, width):
                raise ValueError(
                    f"Segment {index} mask shape {mask.shape} does not match image shape {(height, width)}."
                )

            covered_mask |= mask
            area_px = int(np.count_nonzero(mask))
            x1, y1, x2, y2 = (float(value) for value in segment.box_xyxy)
            defects.append(
                Defect(
                    defect_id=f"defect-{index:03d}",
                    class_name=segment.class_name,
                    bbox_xyxy_px=(x1, y1, x2, y2),
                    confidence=float(segment.detection_confidence),
                    mask_reference=self._mask_reference(
                        result.image_id,
                        index,
                        segment.class_name,
                        image_hash,
                    ),
                    sam_predicted_iou=(
                        None
                        if segment.sam_predicted_iou is None
                        else float(segment.sam_predicted_iou)
                    ),
                    area_px=area_px,
                    area_ratio=area_px / image_area,
                    length_px=None,
                    relative_position=RelativePosition(
                        x_center_ratio=((x1 + x2) / 2.0) / width,
                        y_center_ratio=((y1 + y2) / 2.0) / height,
                    ),
                )
            )

        counts = Counter(defect.class_name for defect in defects)
        timing_ms = {
            key: float(value)
            for key, value in result.timing.items()
            if key.endswith("_ms")
        }
        return VisionResult(
            image_id=result.image_id,
            image_hash=image_hash,
            defects=tuple(defects),
            statistics=VisionStatistics(
                total_defects=len(defects),
                counts_by_class=dict(counts),
                total_area_px=sum(defect.area_px for defect in defects),
                covered_area_ratio=float(np.count_nonzero(covered_mask)) / image_area,
            ),
            metadata=VisionMetadata(
                pipeline_fingerprint=self.pipeline_fingerprint,
                image_shape=result.image_shape,
                generated_at=datetime.now(timezone.utc),
                image_quality=quality_metrics,
                image_quality_thresholds=self.quality_thresholds,
                timing_ms=timing_ms,
            ),
            warnings=warnings,
        )

    def _mask_reference(
        self,
        image_id: str,
        index: int,
        class_name: str,
        image_hash: str,
    ) -> ArtifactReference | None:
        if not self.pipeline.save_masks:
            return None

        mask_path = (
            Path(self.pipeline.output_dir)
            / "masks"
            / image_id
            / f"instance_{index:03d}_{sanitize_name(class_name)}.png"
        ).resolve()
        artifact_root = self.artifact_policy.artifact_root.expanduser().resolve()
        return ArtifactReference(
            artifact_id=f"mask-{image_hash[:12]}-{index:03d}",
            relative_path=mask_path.relative_to(artifact_root).as_posix(),
            media_type="image/png",
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _error(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    details: dict[str, str] | None = None,
) -> ToolErrorEnvelope:
    return ToolErrorEnvelope(
        error=ToolError(
            code=code,
            message=message or code,
            retryable=retryable,
            details=details or {},
        )
    )
