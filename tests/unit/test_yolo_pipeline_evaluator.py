from __future__ import annotations

from yolo_detector.yolo.evaluator import EvalBox
from yolo_detector.yolo.pipeline_evaluator import merge_pipeline_boxes


def test_pipeline_eval_reuses_containment_merge() -> None:
    merged = merge_pipeline_boxes(
        [
            EvalBox(0, (0.0, 0.0, 10.0, 10.0), 0.7),
            EvalBox(0, (2.0, 2.0, 8.0, 8.0), 0.9),
        ],
        containment_threshold=0.95,
        iou_threshold=0.85,
    )

    assert len(merged) == 1
    assert merged[0].xyxy == (0.0, 0.0, 10.0, 10.0)
    assert merged[0].confidence == 0.9


def test_pipeline_eval_does_not_merge_different_classes() -> None:
    merged = merge_pipeline_boxes(
        [
            EvalBox(0, (0.0, 0.0, 10.0, 10.0), 0.8),
            EvalBox(1, (0.0, 0.0, 10.0, 10.0), 0.9),
        ]
    )

    assert len(merged) == 2
