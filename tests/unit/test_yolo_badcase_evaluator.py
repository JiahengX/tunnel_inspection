from __future__ import annotations

from yolo_detector.yolo.evaluator import EvalBox, box_iou, match_class_pair, match_predictions


def test_box_iou() -> None:
    left = EvalBox(0, (0.0, 0.0, 10.0, 10.0))
    right = EvalBox(0, (5.0, 0.0, 15.0, 10.0))

    assert box_iou(left, right) == 1.0 / 3.0


def test_match_predictions_is_same_class_and_one_to_one() -> None:
    ground_truth = [
        EvalBox(0, (0.0, 0.0, 10.0, 10.0)),
        EvalBox(1, (20.0, 20.0, 30.0, 30.0)),
    ]
    predictions = [
        EvalBox(0, (0.0, 0.0, 10.0, 10.0), 0.9),
        EvalBox(0, (1.0, 1.0, 9.0, 9.0), 0.8),
        EvalBox(0, (20.0, 20.0, 30.0, 30.0), 0.7),
    ]

    matched_predictions, matched_ground_truth = match_predictions(predictions, ground_truth, match_iou=0.5)

    assert matched_predictions == {0}
    assert matched_ground_truth == {0}


def test_match_predictions_respects_iou_threshold() -> None:
    ground_truth = [EvalBox(0, (0.0, 0.0, 10.0, 10.0))]
    predictions = [EvalBox(0, (5.0, 0.0, 15.0, 10.0), 0.9)]

    assert match_predictions(predictions, ground_truth, match_iou=0.5) == (set(), set())


def test_match_class_pair_is_cross_class_and_one_to_one() -> None:
    pipe_ground_truth = [
        EvalBox(3, (0.0, 0.0, 10.0, 10.0)),
        EvalBox(3, (1.0, 1.0, 9.0, 9.0)),
    ]
    predictions = [
        EvalBox(2, (0.0, 0.0, 10.0, 10.0), 0.9),
        EvalBox(0, (0.0, 0.0, 10.0, 10.0), 0.8),
    ]

    matched_predictions, matched_ground_truth = match_class_pair(
        predictions,
        pipe_ground_truth,
        prediction_class_id=2,
        ground_truth_class_id=3,
        match_iou=0.5,
    )

    assert matched_predictions == {0}
    assert matched_ground_truth == {0}
