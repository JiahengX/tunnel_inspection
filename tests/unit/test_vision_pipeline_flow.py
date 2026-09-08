from __future__ import annotations

import importlib
import importlib.util
import sys
import types

import numpy as np

from pipelines.vision.pipeline.schemas import Detection, Segmentation


def test_detector_output_is_merged_before_sam(monkeypatch, tmp_path) -> None:
    if importlib.util.find_spec("cv2") is None:
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    pipeline_module = importlib.import_module("pipelines.vision.pipeline.vision_pipeline")

    image = np.zeros((10, 10, 3), dtype=np.uint8)
    monkeypatch.setattr(pipeline_module, "read_rgb", lambda _: image)
    monkeypatch.setattr(pipeline_module, "save_result_outputs", lambda **_: None)

    class Detector:
        def predict(self, image_rgb):
            assert image_rgb is image
            return [
                Detection(np.array([1, 1, 8, 8], dtype=np.float32), 0, "crack", 0.8),
                Detection(np.array([2, 2, 7, 7], dtype=np.float32), 0, "crack", 0.9),
            ]

    class Segmenter:
        received = None

        def segment(self, image_rgb, detections):
            self.received = detections
            detection = detections[0]
            return [
                Segmentation(
                    box_xyxy=detection.box_xyxy,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    detection_confidence=detection.confidence,
                    mask=np.zeros((10, 10), dtype=bool),
                    sam_predicted_iou=0.8,
                )
            ], {"sam_inference_ms": 1.0}

    segmenter = Segmenter()
    pipeline = pipeline_module.VisionPipeline(
        detector=Detector(),
        segmenter=segmenter,
        output_dir=tmp_path,
        padding_ratio=0.0,
        min_padding_pixels=0.0,
    )

    result = pipeline.process_image(tmp_path / "image.jpg")

    assert result.error is None
    assert len(segmenter.received) == 1
    np.testing.assert_array_equal(
        segmenter.received[0].box_xyxy,
        np.array([1, 1, 8, 8], dtype=np.float32),
    )
    assert len(result.segments) == 1
