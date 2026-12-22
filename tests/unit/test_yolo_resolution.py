import csv
import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.scripts import eval_resolution as res
from yolo_detector.scripts.final_experiments import config
from yolo_detector.dataset_config import write_data_yaml
from yolo_detector.yolo.model_loader import load_yolo


def test_native_cache_and_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr("ultralytics.data.utils.check_font", lambda *_: None)
    for folder in ("images/val", "labels/val"):
        (tmp_path / folder).mkdir(parents=True)
    for name in ("H8_50", "second"):
        res.cv2.imwrite(str(tmp_path / f"images/val/{name}.jpg"), np.ones((40, 80, 3), np.uint8) * 120)
        (tmp_path / f"labels/val/{name}.txt").write_text("0 .5 .5 .25 .25")
    write_data_yaml(tmp_path)
    wrapper = load_yolo(config(res.R2)["model"])
    wrapper.model.names = dict(enumerate(res.sweep.CLASS_NAMES))
    path = tmp_path / res.R2 / "weights/best.pt"
    path.parent.mkdir(parents=True)
    wrapper.save(path)
    args = ["--models", "r2", "--runs", str(tmp_path), "--data", str(tmp_path / "data.yaml"),
            "--output", str(tmp_path / "out"), "--imgsz", "960", "128", "--batch", "2", "--device", "cpu"]
    out = res.main(args)
    rows = json.loads((out / "summary.json").read_text())["summary"]
    assert len(rows) == 6
    assert [r["images"] for r in rows] == [2, 1, 1] * 2
    assert len((out / "sampling.csv").read_text().splitlines()) == 9
    assert (out / "case_0_H8_50.jpg").exists()
    assert (out / "sampling_trends.png").exists()
    with (out / "sampling_summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 12
    assert all(float(r["mean_px"]) > 0 for r in summary)
    again = res.main(args)
    runs = json.loads((again / "settings.json").read_text())["runs"]
    assert all(r["reused"] for r in runs) and runs[0]["cache"] != runs[1]["cache"]
    # Compare a separate native 960 run with no observer through the original CLI.
    monkeypatch.setattr(res.sweep, "plot_metric", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["eval_conf_sweep.py", "--model", "r2", str(path),
                                     "--output-root", str(tmp_path / "old"), "--device", "cpu",
                                     "--batch", "2", "--data", str(tmp_path / "data.yaml")])
    res.sweep.main()
    with (tmp_path / "old/conf_sweep_960/metrics.csv").open() as f:
        old = list(csv.DictReader(f))
    new = [r for r in json.loads((out / "summary.json").read_text())["sweep"]
           if r["imgsz"] == 960 and r["subset"] == "val"]
    for expected, actual in zip(old, new, strict=True):
        for key, value in expected.items():
            if key not in ("model", "model_path"):
                assert actual["sweep_" + key if key.startswith("map") else key] == pytest.approx(float(value))


def test_fixed_bins_coverage_and_ap():
    record = dict(image="example", gt_sizes=[31, 32, 96], gt_classes=[0, 1, 1],
                  scores=[.8, .15, .01], classes=[2, 1, 0],
                  iou=[[.9, 0, .85], [0, .7, 0], [.2, 0, 0]])
    reference = {}
    first = res.detection(record, 960, reference)
    second = res.detection(dict(record, gt_sizes=[62, 64, 192]), 1920, reference)
    for image in (first, second):
        row, sizes = res.metrics([image], .15)
        assert row["small_crack_gt"] == 1 and row["small_crack_recall"] == 0
        assert row["small_crack_any_coverage_0.5"] == 1
        assert row["small_crack_same_coverage_0.5"] == 0
        assert row["all_any_coverage_0.1"] == pytest.approx(2 / 3)
        assert row["all_any_coverage_0.3"] == pytest.approx(1 / 3)
        assert [r["gt_count"] for r in sizes[:3]] == [1, 1, 1]
        assert row["map50"] == 0
        assert res.native_ap([image], [image.scores > .001])[0] > 0
        low, _ = res.metrics([image], .005)
        assert low["weighted_f2"] == pytest.approx((low["crack_f2"] + 2 * low["spalling_f2"]) / 3)
    scaled = res.detection(dict(record, original=[960, 1920], gt_sizes=[62, 64, 192]), 1920, {})
    np.testing.assert_array_equal(first.gt_sizes, scaled.gt_sizes)


def test_radii_at_gt_center_and_cli():
    args = res.parse_args([])
    assert len(args.models) * len(args.imgsz) == 12
    assert args.imgsz == [960, 1280, 1536, 1920]
    with pytest.raises(SystemExit):
        res.parse_args(["--imgsz", "961"])
    observer = res.Observation(True)
    observer.query, observer.head_sizes = (4, 8), np.array([[4, 2]] * 8)
    stats = torch.zeros(1, 32, 4)
    stats[0, 10] = torch.tensor([1., 2., 3., 4.])
    observer.chunks = list(stats.split(7, dim=1))
    fields = observer.fields(0, dict(imgsz=(16, 32), ori_shape=(16, 32), ratio_pad=((1, 1), (0, 0)),
                                     bboxes=torch.tensor([[8., 4., 12., 8.]])))
    assert fields["radii_px"] == [[8., 16., 24., 32.]]


def test_small_crack_coverage_is_independent_of_one_to_one_recall():
    # A single prediction covers two GTs, including one exactly at the IoU boundary.
    record = dict(image="overlap", gt_sizes=[15, 24, 32], gt_classes=[0, 0, 0],
                  scores=[.8], classes=[0], iou=[[.9], [.5], [.1]])
    image = res.detection(record, 960, {})
    row, _ = res.metrics([image], .15, ap=False)
    assert row["small_crack_gt"] == row["small_crack_covered_count"] == 2
    assert row["small_crack_any_coverage_0.5"] == 1
    assert row["small_crack_tp"] == 1 and row["small_crack_recall"] == .5
    assert (row["tp_count"], row["total_fp_count"], row["fn_count"]) == (1, 0, 2)
    assert row["micro_precision"] == 1 and row["micro_recall"] == pytest.approx(1/3)
    assert row["macro_precision"] == row["precision"] == pytest.approx(1/3)
    assert row["macro_recall"] == row["recall"] == pytest.approx(1/9)
    high, _ = res.metrics([image], .9, ap=False)
    assert high["small_crack_covered_count"] == high["small_crack_any_coverage_0.5"] == 0
    wrong = res.detection(dict(record, classes=[2]), 960, {})
    row, _ = res.metrics([wrong], .15, ap=False)
    assert row["small_crack_covered_count"] == 2 and row["small_crack_recall"] == 0
    assert row["total_fp_count"] == 1 and row["background_fp_count"] == 0
    large = res.detection(dict(record, gt_sizes=[32, 33, 34]), 960, {})
    row, _ = res.metrics([large], .15, ap=False)
    assert row["small_crack_gt"] == row["small_crack_covered_count"] == 0
    assert row["small_crack_any_coverage_0.5"] is None
