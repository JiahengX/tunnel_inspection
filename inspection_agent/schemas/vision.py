"""JSON-safe contracts for the future vision tool adapter."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

from inspection_agent.schemas.common import (
    SCHEMA_VERSION,
    ArtifactReference,
    NonEmptyString,
    SchemaVersion,
    Sha256,
)


FiniteNonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Ratio = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
PixelCoordinate = Annotated[float, Field(ge=0, allow_inf_nan=False)]
BoundingBox = tuple[PixelCoordinate, PixelCoordinate, PixelCoordinate, PixelCoordinate]


class RelativePosition(BaseModel):
    """Defect center expressed in normalized image coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x_center_ratio: Ratio
    y_center_ratio: Ratio


class Defect(BaseModel):
    """One defect detected in a single VisionResult."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    defect_id: NonEmptyString = Field(max_length=128)
    class_name: NonEmptyString = Field(max_length=128)
    bbox_xyxy_px: BoundingBox
    confidence: Ratio
    mask_reference: ArtifactReference | None = None
    sam_predicted_iou: Ratio | None = None
    area_px: int = Field(ge=0)
    area_ratio: Ratio
    length_px: None = None
    relative_position: RelativePosition

    @model_validator(mode="after")
    def validate_bbox_order(self) -> "Defect":
        x1, y1, x2, y2 = self.bbox_xyxy_px
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox_xyxy_px must satisfy x2 > x1 and y2 > y1")
        return self


class VisionStatistics(BaseModel):
    """Image-level deterministic statistics derived from vision output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_defects: int = Field(ge=0)
    counts_by_class: dict[NonEmptyString, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    total_area_px: int = Field(default=0, ge=0)
    covered_area_ratio: Ratio = 0.0


class ImageQualityMetrics(BaseModel):
    """Deterministic blur, exposure, and resolution measurements."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    blur_variance: FiniteNonNegativeFloat
    mean_brightness: Ratio
    dark_pixel_ratio: Ratio
    bright_pixel_ratio: Ratio


class ImageQualityThresholds(BaseModel):
    """Threshold snapshot used to derive deterministic quality warnings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_width_px: int = Field(gt=0)
    min_height_px: int = Field(gt=0)
    min_blur_variance: FiniteNonNegativeFloat
    dark_pixel_threshold: Ratio
    bright_pixel_threshold: Ratio
    max_dark_pixel_ratio: Ratio
    max_bright_pixel_ratio: Ratio


class VisionMetadata(BaseModel):
    """Version and provenance needed to decide whether vision output is reusable."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = SCHEMA_VERSION
    pipeline_fingerprint: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
    image_shape: tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]]
    generated_at: AwareDatetime
    area_measurement: Literal["mask_pixel_count"] = "mask_pixel_count"
    image_quality: ImageQualityMetrics
    image_quality_thresholds: ImageQualityThresholds
    timing_ms: dict[str, FiniteNonNegativeFloat] = Field(default_factory=dict)


class VisionResult(BaseModel):
    """Serializable result returned by the future vision tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_id: NonEmptyString = Field(max_length=256)
    image_hash: Sha256
    defects: tuple[Defect, ...] = ()
    statistics: VisionStatistics
    metadata: VisionMetadata
    warnings: tuple[NonEmptyString, ...] = ()

    @property
    def cache_key(self) -> str:
        """Return the canonical Phase 1 representation of the vision cache key."""

        return f"{self.image_hash}:{self.metadata.pipeline_fingerprint}"

    @model_validator(mode="after")
    def validate_result_consistency(self) -> "VisionResult":
        defect_ids = [defect.defect_id for defect in self.defects]
        if len(defect_ids) != len(set(defect_ids)):
            raise ValueError("defect_id must be unique within a VisionResult")
        if self.statistics.total_defects != len(self.defects):
            raise ValueError("statistics.total_defects must match defects")
        return self


class VisionRequest(BaseModel):
    """Minimal input contract for the future vision tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: SchemaVersion = SCHEMA_VERSION
    image_reference: ArtifactReference
    expected_image_sha256: Sha256
