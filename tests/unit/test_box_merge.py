import numpy as np

from pipelines.vision.pipeline.schemas import Detection
from pipelines.vision.utils.box_utils import merge_duplicate_detections


def _detection(box, class_id=0, confidence=0.8) -> Detection:
    return Detection(
        box_xyxy=np.asarray(box, dtype=np.float32),
        class_id=class_id,
        class_name=f"class-{class_id}",
        confidence=confidence,
    )


def _merge(left, right):
    return merge_duplicate_detections(
        [left, right],
        containment_threshold=0.95,
        iou_threshold=0.85,
    )


def test_95_percent_containment_merges() -> None:
    assert len(_merge(_detection([0, 0, 10, 10]), _detection([0, 0, 10, 9.5]))) == 1


def test_below_containment_and_iou_threshold_does_not_merge() -> None:
    assert len(_merge(_detection([0, 0, 10, 10]), _detection([1, 1, 11, 11]))) == 2


def test_high_iou_same_class_merges() -> None:
    # Intersection covers <95% of either box, so this exercises the IoU rule.
    assert len(_merge(_detection([0, 0, 10, 10]), _detection([0.4, 0.4, 10.4, 10.4]))) == 1


def test_different_classes_do_not_merge() -> None:
    assert len(
        _merge(_detection([0, 0, 10, 10], class_id=0), _detection([0, 0, 10, 10], class_id=1))
    ) == 2


def test_fully_contained_boxes_merge_to_outer_bbox() -> None:
    merged = _merge(
        _detection([0, 0, 10, 10], confidence=0.7),
        _detection([2, 2, 8, 8], confidence=0.9),
    )

    assert len(merged) == 1
    np.testing.assert_array_equal(merged[0].box_xyxy, np.array([0, 0, 10, 10], dtype=np.float32))
