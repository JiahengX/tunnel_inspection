"""Vision pipeline for synchronous YOLO detection and SAM segmentation."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Iterable

from pipelines.vision.pipeline.schemas import Detection, SegmentationResult
from pipelines.vision.utils.artifact_names import sanitize_name
from pipelines.vision.utils.box_utils import expand_box, is_valid_box, merge_duplicate_detections
from pipelines.vision.utils.image_utils import read_rgb
from pipelines.vision.utils.visualization import save_result_outputs


class VisionPipeline:
    def __init__(
        self,
        detector,
        segmenter,
        output_dir: str | Path,
        padding_ratio: float = 0.05,
        min_padding_pixels: float = 4.0,
        min_box_size: float = 2.0,
        box_merge_enabled: bool = True,
        box_merge_containment_threshold: float = 0.95,
        box_merge_iou_threshold: float = 0.85,
        save_masks: bool = True,
        save_visualizations: bool = True,
        save_json: bool = True,
    ) -> None:
        self.detector = detector
        self.segmenter = segmenter
        self.output_dir = Path(output_dir)
        self.padding_ratio = padding_ratio
        self.min_padding_pixels = min_padding_pixels
        self.min_box_size = min_box_size
        self.box_merge_enabled = box_merge_enabled
        self.box_merge_containment_threshold = box_merge_containment_threshold
        self.box_merge_iou_threshold = box_merge_iou_threshold
        self.save_masks = save_masks
        self.save_visualizations = save_visualizations
        self.save_json = save_json

    def process_image(self, image_path: str | Path) -> SegmentationResult:
        image_path = Path(image_path)
        total_start = time.perf_counter()
        timing: dict[str, float] = {}

        try:
            start = time.perf_counter()
            image_rgb = read_rgb(image_path)
            timing["image_read_ms"] = (time.perf_counter() - start) * 1000.0
            height, width = image_rgb.shape[:2]

            start = time.perf_counter()
            detections = self.detector.predict(image_rgb)
            timing["yolo_inference_ms"] = (time.perf_counter() - start) * 1000.0
            timing["num_yolo_detections"] = float(len(detections))

            start = time.perf_counter()
            if self.box_merge_enabled:
                detections = merge_duplicate_detections(
                    detections,
                    containment_threshold=self.box_merge_containment_threshold,
                    iou_threshold=self.box_merge_iou_threshold,
                )
            timing["box_merge_ms"] = (time.perf_counter() - start) * 1000.0
            timing["num_merged_detections"] = float(len(detections))

            start = time.perf_counter()
            detections = self._postprocess_boxes(detections, width, height)
            timing["box_postprocess_ms"] = (time.perf_counter() - start) * 1000.0

            segments, sam_timing = self.segmenter.segment(image_rgb, detections)
            timing.update(sam_timing)

            result = SegmentationResult(
                image_id=image_path.stem,
                image_path=image_path,
                image_shape=(height, width),
                segments=segments,
                timing=timing,
            )

            start = time.perf_counter()
            save_result_outputs(
                result=result,
                image_rgb=image_rgb,
                output_dir=self.output_dir,
                save_masks=self.save_masks,
                save_visualization=self.save_visualizations,
                save_json=self.save_json,
            )
            timing["result_save_ms"] = (time.perf_counter() - start) * 1000.0
            timing["end_to_end_ms"] = (time.perf_counter() - total_start) * 1000.0
            timing["num_detections"] = float(len(detections))
            timing["num_segments"] = float(len(segments))
            return result

        except Exception as exc:
            timing["end_to_end_ms"] = (time.perf_counter() - total_start) * 1000.0
            result = SegmentationResult(
                image_id=image_path.stem,
                image_path=image_path,
                image_shape=(0, 0),
                segments=[],
                timing=timing,
                error=str(exc),
            )
            save_result_outputs(
                result=result,
                image_rgb=None,
                output_dir=self.output_dir,
                save_masks=False,
                save_visualization=False,
                save_json=self.save_json,
            )
            return result

    def process_images(self, image_paths: Iterable[str | Path]) -> list[SegmentationResult]:
        results = [self.process_image(path) for path in image_paths]
        self.write_summary(results)
        return results

    def write_summary(self, results: list[SegmentationResult]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=(
                    "image_id",
                    "image_path",
                    "instance_id",
                    "class_id",
                    "class_name",
                    "confidence",
                    "sam_predicted_iou",
                    "box_xyxy",
                    "mask_path",
                    "error",
                ),
            )
            writer.writeheader()
            for result in results:
                if not result.segments:
                    writer.writerow(
                        {
                            "image_id": result.image_id,
                            "image_path": str(result.image_path),
                            "instance_id": "",
                            "class_id": "",
                            "class_name": "",
                            "confidence": "",
                            "sam_predicted_iou": "",
                            "box_xyxy": "",
                            "mask_path": "",
                            "error": result.error or "",
                        }
                    )
                    continue

                for idx, segment in enumerate(result.segments):
                    mask_path = (
                        self.output_dir
                        / "masks"
                        / result.image_id
                        / f"instance_{idx:03d}_{sanitize_name(segment.class_name)}.png"
                    )
                    writer.writerow(
                        {
                            "image_id": result.image_id,
                            "image_path": str(result.image_path),
                            "instance_id": idx,
                            "class_id": segment.class_id,
                            "class_name": segment.class_name,
                            "confidence": f"{segment.detection_confidence:.6f}",
                            "sam_predicted_iou": ""
                            if segment.sam_predicted_iou is None
                            else f"{segment.sam_predicted_iou:.6f}",
                            "box_xyxy": json.dumps([round(float(v), 3) for v in segment.box_xyxy.tolist()]),
                            "mask_path": str(mask_path),
                            "error": "",
                        }
                    )

        with (self.output_dir / "timing.csv").open("w", newline="", encoding="utf-8") as f:
            timing_keys = sorted({key for result in results for key in result.timing})
            writer = csv.DictWriter(f, fieldnames=("image_id", "image_path", "error", *timing_keys))
            writer.writeheader()
            for result in results:
                row = {"image_id": result.image_id, "image_path": str(result.image_path), "error": result.error or ""}
                row.update({key: f"{value:.3f}" for key, value in result.timing.items()})
                writer.writerow(row)

    def _postprocess_boxes(self, detections: list[Detection], width: int, height: int) -> list[Detection]:
        processed: list[Detection] = []
        for det in detections:
            box = expand_box(
                det.box_xyxy,
                width,
                height,
                padding_ratio=self.padding_ratio,
                min_padding=self.min_padding_pixels,
            )
            if not is_valid_box(box, self.min_box_size):
                continue
            processed.append(
                Detection(
                    box_xyxy=box,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                )
            )
        return processed


# Backward-compatible name for existing callers.
SyncYoloSamPipeline = VisionPipeline
