from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from yolo_detector.scripts import eval_conf_sweep as sweep
from yolo_detector.yolo.recall_sweep import ImageDetections, evaluate_threshold, recall_at_budgets


def sample_record(image="synthetic.jpg"):
    return {
        "image": str(image),
        "scores": [0.9, 0.8, 0.7, 0.6, 0.25, 0.51], "classes": [0, 2, 0, 0, 2, 1],
        "gt_classes": [0, 1, 2, 0], "gt_sizes": [31, 32, 96, 20],
        "iou": [
            [0.5, 0.9, 0.8, 0, 0, 0], [0, 0, 0, 0.6, 0, 0],
            [0, 0, 0, 0, 0.9, 0], [0, 0, 0.55, 0, 0, 0],
        ],
    }


def test_legacy_cli_and_repeatable_model_entries():
    old = sweep.parse_args(["--model-a", "a.pt", "--label-a", "A", "--model-b", "b.pt", "--label-b", "B"])
    new = sweep.parse_args(["--model", "A", "a.pt", "--model", "B", "b.pt", "--model", "C", "c.pt"])
    assert old.models == new.models[:2] == [("A", Path("a.pt")), ("B", Path("b.pt"))]
    assert old.imgsz == 960 and old.thresholds == sweep.CONFIDENCE_THRESHOLDS


def test_threshold_confusion_f2_coverage_and_size_buckets(monkeypatch):
    from yolo_detector.yolo import recall_sweep

    monkeypatch.setattr(recall_sweep, "native_ap", lambda *_: (0.1, 0.05))
    image = ImageDetections.from_record(sample_record(), 0.5)
    metrics, matrix, size_rows = evaluate_threshold([image], 0.25, 0.5, (32, 96))
    assert metrics["tp_count"] == 1  # Higher-IoU wrong-class box cannot steal the correct match.
    assert metrics["wrong_class_fp_count"] == 1 and matrix[0][1] == 1
    assert metrics["background_fp_count"] == 3  # Includes the unmatched same-class duplicate.
    assert metrics["total_fp_count"] == metrics["fp_per_image"] == 4
    assert metrics["fn_count"] == 3 and matrix[3][2] == 1  # Score equal to threshold is excluded.
    assert metrics["crack_f2"] == pytest.approx(5 / 11)
    assert metrics["gt_coverage"] == 0.75  # Two GT can be covered by one prediction.
    assert [(row["gt_count"], row["tp_count"], row["covered_count"]) for row in size_rows[:3]] == [
        (2, 1, 2), (1, 0, 1), (1, 0, 0),
    ]
    strict = ImageDetections.from_record(sample_record(), 0.5)
    correct, _ = strict.match(strict.scores > 0.8)
    assert correct == {0}  # The exact IoU boundary is included.


def test_recall_at_all_fp_budgets_matches_brute_force():
    images = [
        ImageDetections.from_record(sample_record(), 0.5),
        ImageDetections.from_record(
            {"scores": [0.8, 0.7], "classes": [0, 1], "gt_classes": [1], "gt_sizes": [40], "iou": [[0.7, 0.8]]},
            0.5,
        ),
    ]
    budgets = [("total_fp", 0), ("total_fp", 1), ("fp_per_image", 1.5), ("total_fp", 10)]
    floor = 0.001
    thresholds = sorted({1.0, floor, *(float(score) for image in images for score in image.scores)}, reverse=True)
    for actual, (kind, budget) in zip(recall_at_budgets(images, floor, budgets), budgets, strict=True):
        acceptable = []
        for threshold in thresholds:
            tp = fp = 0
            for image in images:
                active = image.scores > threshold
                gt, _ = image.match(active)
                tp += len(gt)
                fp += int(active.sum()) - len(gt)
            if (fp if kind == "total_fp" else fp / len(images)) <= budget:
                acceptable.append((tp, -fp, threshold))
        tp, minus_fp, threshold = max(acceptable)
        assert (actual["tp_count"], actual["total_fp_count"], actual["conf"]) == (tp, -minus_fp, threshold)
        assert actual["recall"] == pytest.approx(tp / 5)


def test_cache_reuse_and_invalidation(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    image = images / "sample.jpg"
    image.touch()
    labels = tmp_path / "labels"
    labels.mkdir()
    label = labels / "sample.txt"
    label.write_text("first", encoding="utf-8")
    model = tmp_path / "weights.pt"
    model.write_bytes(b"weights")
    data = tmp_path / "data.yaml"
    data.touch()
    calls = []

    class FakeEvaluator:
        def __init__(self, *_args, **_kwargs):
            calls.append(1)

        def collect_validation_detections(self, *_args, **_kwargs):
            return [sample_record(image)]

    monkeypatch.setattr(sweep, "YOLOEvaluator", FakeEvaluator)
    settings = {"split": "val", "dataset": sweep.dataset_fingerprint([image])}
    records, first, hit = sweep.load_predictions(model, data, [image], tmp_path, settings, {}, tmp_path / "native")
    assert records == [sample_record(image)] and not hit
    assert sweep.load_predictions(model, data, [image], tmp_path, settings, {}, tmp_path / "native")[1:] == (first, True)
    assert len(calls) == 1
    label.write_text("other", encoding="utf-8")  # Same length, but different labels must invalidate the cache.
    settings["dataset"] = sweep.dataset_fingerprint([image])
    _, second, hit = sweep.load_predictions(model, data, [image], tmp_path, settings, {}, tmp_path / "native")
    assert second != first and not hit
    assert len(calls) == 2


def test_native_ap_rematches_after_confidence_filtering():
    pytest.importorskip("ultralytics")
    image = ImageDetections.from_record({
        "scores": [0.9, 0.05], "classes": [0, 0], "gt_classes": [0], "gt_sizes": [32], "iou": [[0.6, 0.9]],
    }, 0.5)
    metrics, _, _ = evaluate_threshold([image], 0.1, 0.5, (32, 96))
    assert metrics["map50"] > 0.9 and 0 < metrics["map50_95"] < metrics["map50"]
    assert np.isfinite(metrics["f2"])
