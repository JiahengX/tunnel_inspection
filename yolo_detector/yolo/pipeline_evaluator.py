"""Evaluate YOLO detections after the Vision Pipeline's box merge step."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from pipelines.vision.pipeline.schemas import Detection
from pipelines.vision.utils.box_utils import merge_duplicate_detections
from yolo_detector.yolo.evaluator import (
    EvalBox,
    YOLOEvaluator,
    _box_payload,
    _dataset_split,
    _draw_labeled_box,
    _label_path,
    _prediction_boxes,
    _read_ground_truth,
    match_predictions,
)


def merge_pipeline_boxes(
    predictions: list[EvalBox],
    containment_threshold: float = 0.95,
    iou_threshold: float = 0.85,
) -> list[EvalBox]:
    """Reuse the Vision Pipeline's same-class connected-component box merge."""
    detections = [
        Detection(
            box_xyxy=np.asarray(prediction.xyxy, dtype=np.float32),
            class_id=prediction.class_id,
            class_name=str(prediction.class_id),
            confidence=float(prediction.confidence or 0.0),
        )
        for prediction in predictions
    ]
    merged = merge_duplicate_detections(
        detections,
        containment_threshold=containment_threshold,
        iou_threshold=iou_threshold,
    )
    return [
        EvalBox(
            class_id=detection.class_id,
            xyxy=tuple(float(value) for value in detection.box_xyxy),
            confidence=detection.confidence,
        )
        for detection in merged
    ]


def build_pipeline_merge_validator(containment_threshold: float, merge_iou_threshold: float):
    """Create an Ultralytics validator that merges boxes after native NMS."""
    import torch
    from ultralytics.models.yolo.detect import DetectionValidator

    class PipelineMergeValidator(DetectionValidator):
        def postprocess(self, predictions):
            outputs = super().postprocess(predictions)
            return [self._merge_output(output) for output in outputs]

        @staticmethod
        def _merge_output(output):
            if isinstance(output, dict):
                bboxes = output["bboxes"]
                confidences = output["conf"]
                class_ids = output["cls"]
                if not len(bboxes):
                    return output
                eval_boxes = [
                    EvalBox(
                        class_id=int(class_id.item()),
                        xyxy=tuple(float(value) for value in coordinates.detach().cpu().tolist()),
                        confidence=float(confidence.item()),
                    )
                    for coordinates, confidence, class_id in zip(bboxes, confidences, class_ids)
                ]
                merged = merge_pipeline_boxes(eval_boxes, containment_threshold, merge_iou_threshold)
                result = dict(output)
                result["bboxes"] = torch.tensor(
                    [box.xyxy for box in merged], dtype=bboxes.dtype, device=bboxes.device
                ).reshape(-1, 4)
                result["conf"] = torch.tensor(
                    [box.confidence for box in merged], dtype=confidences.dtype, device=confidences.device
                )
                result["cls"] = torch.tensor(
                    [box.class_id for box in merged], dtype=class_ids.dtype, device=class_ids.device
                )
                if "extra" in result:
                    extra = result["extra"]
                    extra_width = extra.shape[1] if extra.ndim == 2 else 0
                    result["extra"] = torch.empty(
                        (len(merged), extra_width), dtype=extra.dtype, device=extra.device
                    )
                return result

            if not len(output):
                return output
            eval_boxes = [
                EvalBox(
                    class_id=int(row[5].item()),
                    xyxy=tuple(float(value) for value in row[:4].detach().cpu().tolist()),
                    confidence=float(row[4].item()),
                )
                for row in output
            ]
            merged = merge_pipeline_boxes(eval_boxes, containment_threshold, merge_iou_threshold)
            return torch.tensor(
                [(*box.xyxy, box.confidence, box.class_id) for box in merged],
                dtype=output.dtype,
                device=output.device,
            ).reshape(-1, 6)

    return PipelineMergeValidator


class PipelineYOLOEvaluator(YOLOEvaluator):
    """YOLO evaluator with the deployed Vision Pipeline box merge applied."""

    def evaluate_pipeline(
        self,
        data: str | Path | None = None,
        split: str = "val",
        containment_threshold: float = 0.95,
        merge_iou_threshold: float = 0.85,
        **overrides: Any,
    ):
        predict_cfg = dict(self.config.get("predict", {}))
        predict_cfg.pop("box_padding_ratio", None)
        predict_cfg.pop("min_box_size", None)
        predict_cfg.update(overrides)
        validator = build_pipeline_merge_validator(containment_threshold, merge_iou_threshold)
        return self.model.val(
            validator=validator,
            data=str(self.data_path(data)),
            split=split,
            **predict_cfg,
        )

    def diagnose_pipe_to_water_stain_pipeline(
        self,
        data: str | Path,
        split: str = "test",
        confidence: float = 0.01,
        nms_iou: float = 0.5,
        match_iou: float = 0.5,
        image_size: int = 1760,
        device: str = "cuda:0",
        containment_threshold: float = 0.95,
        merge_iou_threshold: float = 0.85,
    ) -> dict[str, Any]:
        return self.diagnose_pipe_to_water_stain(
            data=data,
            split=split,
            confidence=confidence,
            nms_iou=nms_iou,
            match_iou=match_iou,
            image_size=image_size,
            device=device,
            prediction_postprocess=lambda predictions: merge_pipeline_boxes(
                predictions,
                containment_threshold=containment_threshold,
                iou_threshold=merge_iou_threshold,
            ),
        )

    def export_pipeline_badcases(
        self,
        output_dir: str | Path,
        data: str | Path | None = None,
        split: str = "val",
        confidence: float = 0.02,
        nms_iou: float = 0.7,
        match_iou: float = 0.5,
        image_size: int = 1280,
        device: str = "cuda:0",
        containment_threshold: float = 0.95,
        merge_iou_threshold: float = 0.85,
    ) -> dict[str, Any]:
        import cv2

        if not 0.0 <= match_iou <= 1.0:
            raise ValueError("match_iou must be between 0 and 1")

        data_path = self.data_path(data)
        image_paths, class_names = _dataset_split(data_path, split)
        model_names = getattr(self.model, "names", {})
        if isinstance(model_names, list):
            model_names = {index: name for index, name in enumerate(model_names)}
        class_names = {**{int(index): str(name) for index, name in model_names.items()}, **class_names}

        output_path = Path(output_dir).expanduser().resolve()
        output_path.mkdir(parents=True, exist_ok=True)
        cases: list[dict[str, Any]] = []

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                raise OSError(f"Failed to read evaluation image: {image_path}")
            image_height, image_width = image.shape[:2]
            ground_truth = _read_ground_truth(_label_path(image_path), image_width, image_height)
            results = self.model.predict(
                source=str(image_path),
                conf=confidence,
                iou=nms_iou,
                imgsz=image_size,
                device=device,
                verbose=False,
            )
            raw_predictions = _prediction_boxes(results[0]) if results else []
            predictions = merge_pipeline_boxes(
                raw_predictions,
                containment_threshold=containment_threshold,
                iou_threshold=merge_iou_threshold,
            )
            matched_predictions, matched_ground_truth = match_predictions(predictions, ground_truth, match_iou)
            false_positive_count = len(predictions) - len(matched_predictions)
            false_negative_count = len(ground_truth) - len(matched_ground_truth)
            if false_positive_count == 0 and false_negative_count == 0:
                continue

            visualization = image.copy()
            for index, prediction in enumerate(predictions):
                if index in matched_predictions:
                    continue
                class_name = class_names.get(prediction.class_id, str(prediction.class_id))
                label = f"PRED FP {class_name} {prediction.confidence:.3f}"
                _draw_labeled_box(visualization, prediction, label, (0, 0, 255))
            for index, gt_box in enumerate(ground_truth):
                if index in matched_ground_truth:
                    continue
                class_name = class_names.get(gt_box.class_id, str(gt_box.class_id))
                _draw_labeled_box(visualization, gt_box, f"GT FN {class_name}", (0, 255, 255))

            output_file = output_path / f"{image_path.stem}_badcase.jpg"
            if not cv2.imwrite(str(output_file), visualization):
                raise OSError(f"Failed to write bad-case image: {output_file}")
            cases.append(
                {
                    "image": str(image_path),
                    "visualization": str(output_file),
                    "raw_predictions": len(raw_predictions),
                    "merged_predictions": len(predictions),
                    "tp": len(matched_predictions),
                    "fp": false_positive_count,
                    "fn": false_negative_count,
                    "predictions": [
                        _box_payload(box, index in matched_predictions) for index, box in enumerate(predictions)
                    ],
                    "ground_truth": [
                        _box_payload(box, index in matched_ground_truth) for index, box in enumerate(ground_truth)
                    ],
                }
            )

        manifest = {
            "mode": "yolo_native_nms_then_pipeline_box_merge",
            "data": str(data_path),
            "split": split,
            "confidence": confidence,
            "nms_iou": nms_iou,
            "match_iou": match_iou,
            "merge_containment_threshold": containment_threshold,
            "merge_iou_threshold": merge_iou_threshold,
            "images_evaluated": len(image_paths),
            "badcase_images": len(cases),
            "total_fp": sum(case["fp"] for case in cases),
            "total_fn": sum(case["fn"] for case in cases),
            "cases": cases,
        }
        manifest_path = output_path / "badcases.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"Pipeline bad cases: {len(cases)}/{len(image_paths)} images, "
            f"FP={manifest['total_fp']}, FN={manifest['total_fn']}"
        )
        print(f"Pipeline bad-case visualizations: {output_path}")
        print(f"Pipeline bad-case manifest: {manifest_path}")
        return manifest
