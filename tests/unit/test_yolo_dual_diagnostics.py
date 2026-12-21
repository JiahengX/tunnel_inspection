import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")
from yolo_detector.dataset_config import write_data_yaml
from yolo_detector.scripts import eval_resolution as res
from yolo_detector.scripts.final_experiments import config, DUAL_R2
from yolo_detector.yolo import candidate_trace as trace, dual_bn as bn
from yolo_detector.yolo.model_loader import load_yolo


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr("ultralytics.data.utils.check_font", lambda *_: None)
    for split, name in [("train", "sample"), ("val", "H8_50"), ("val", "second")]:
        for folder in ("images", "labels"):
            (tmp_path / folder / split).mkdir(parents=True, exist_ok=True)
        res.cv2.imwrite(str(tmp_path / f"images/{split}/{name}.jpg"), np.full((40, 80, 3), 120, np.uint8))
        (tmp_path / f"labels/{split}/{name}.txt").write_text("0 .5 .5 .025 .025")
    write_data_yaml(tmp_path)
    wrapper = load_yolo(config(DUAL_R2)["model"])
    wrapper.model.names = dict(enumerate(res.sweep.CLASS_NAMES))
    path = tmp_path / DUAL_R2 / "weights/best.pt"
    path.parent.mkdir(parents=True)
    wrapper.save(path)
    return tmp_path / "data.yaml", path


def test_observer(dataset, tmp_path):
    data, path = dataset
    images = bn.train_images(data, data, None, 0)
    assert [p.stem for p in images] == ["sample"]
    stats = bn.calibrate(path, images, "cpu")
    assert stats["elements"] == {"P2": 240**2, "P3": 120**2}
    evaluator = res.sweep.YOLOEvaluator(res.sweep.PREDICT_CONFIG, model_path=path)
    args = dict(res.NATIVE, imgsz=960, batch=1, device="cpu", project=str(tmp_path), workers=0)
    original = evaluator.collect_validation_detections(data, "val", res.sweep.CLASS_NAMES, **args)
    observed = evaluator.collect_validation_detections(data, "val", res.sweep.CLASS_NAMES, **args,
        observer=trace.Observer([300, 1000, "raw"], tmp_path, "A", stats))
    for a, b in zip(original, observed, strict=True):
        assert all(b[k] == v for k, v in a.items())
        trace.materialize(b, tmp_path, 300)
        assert b["audit"]["1000"]["detect_shape"] == [1, 1000, 6]
        assert b["moments"]["valid/P2/input"][0] < b["moments"]["all/P2/input"][0]
    (tmp_path / "images/train/sample.jpg").rename(tmp_path / "images/train/second.jpg")
    with pytest.raises(ValueError, match="overlaps"):
        bn.train_images(data, data, None, 0)


def test_complete_smoke(dataset, tmp_path):
    from yolo_detector.scripts import diagnose_candidate_cap as cli
    data, _ = dataset
    for name in (res.R2, "r2_p2_self_sampling"):
        wrapper = load_yolo(config(name)["model"])
        wrapper.model.names = dict(enumerate(res.sweep.CLASS_NAMES))
        path = tmp_path / name / "weights/best.pt"
        path.parent.mkdir(parents=True)
        wrapper.save(path)
    args = ["--runs", str(tmp_path), "--device", "cpu", "--output", str(tmp_path / "out"),
            "--data", str(data), "--calibration-data", str(data), "--val-limit", "2"]
    out = cli.main(args)
    assert len(json.loads((out / "bn/summary.json").read_text())["features"]) == 8
    assert len(json.loads((out / "joint/summary.json").read_text())["summary"]) == 18
    assert len(json.loads((out / "candidate_cap/summary.json").read_text())["summary"]) == 63
    again = cli.main(args)
    assert all(r["reused"] for r in json.loads((again / "settings.json").read_text())["runs"])


def test_chan_and_bn_restoration():
    from yolo_detector.yolo.yolo.sfs import ResidualDualSourceSFS
    values = torch.randn(21, 3, dtype=torch.float64) + 1e6
    moments = bn.Moments()
    for x in values.split([2, 8, 11]):
        moments.add(x)
    mean, variance = moments.running()
    np.testing.assert_allclose(mean, values.mean(0), atol=1e-9)
    np.testing.assert_allclose(variance, values.var(0), atol=1e-9)
    layer = ResidualDualSourceSFS(64, 64, 8, 5, (0, 30, 60, 90, 120, 150), 1., 1., 1024, 6, True, 2., 1.).eval()
    inputs = [torch.randn(1, 64, 3, 4), torch.randn(1, 64, 6, 8), torch.randn(1, 128, 6, 8)]
    layer.alpha.data.fill_(1.)
    saved = {k: v.clone() for k, v in layer.state_dict().items()}
    original = layer(inputs)
    stats = {k: [[mu]*64, [1.]*64] for k, mu in (("P2", 2.), ("P3", -2.), ("shared", .5))}
    for mode in "ABCD":
        probe = bn.KeyProbe(layer, mode, stats)
        with probe.observe():
            output = layer(inputs)
            assert probe.calls == ["P2", "P3"]
            for source in probe.calls:
                x, y = (probe.features[source, stage] for stage in ("input", "bn"))
                if mode == "D":
                    assert y.mean((0, 2, 3)).abs().max() < 1e-5
                else:
                    mu = 0. if mode == "A" else stats["shared" if mode == "B" else source][0][0]
                    torch.testing.assert_close(y, (x - mu) / np.sqrt(1 + probe.bn.eps))
        assert torch.equal(original, output) == (mode == "A")
        assert not probe.bn._forward_hooks
        assert torch.equal(original, layer(inputs))
        assert all(torch.equal(v, saved[k]) for k, v in layer.state_dict().items())


def test_dense_pairs_and_attribution(tmp_path):
    from ultralytics.nn.modules.head import Detect
    from yolo_detector.yolo.dual_report import attribute
    head = Detect(nc=3, ch=(64, 128, 256)).eval()
    head.agnostic_nms = False
    decoded = torch.tensor([[[0., 0., 5., 5., .4, .9, .2], [10., 10., 15., 15., .3, .1, .01],
                             [20., 20., 25., 25., .8, .75, .01]]])
    gt = dict(bboxes=decoded[0, :2, :4], cls=torch.zeros(2))
    result = trace.trace(head, decoded, gt, [1, 2, 3, "raw"], tmp_path / "dense.npz")
    assert head.max_det == 300
    with np.load(tmp_path / "dense.npz") as data:
        assert [len(data[k]) for k in ("1", "2", "3", "raw")] == [1, 2, 3, 9]
        for row, anchor in zip(data["raw"], data["raw_anchors"]):
            np.testing.assert_array_equal(row[:4], decoded[0, anchor, :4])
            assert row[4] == decoded[0, anchor, 4+int(row[5])]
    a, b = result["evidence"]
    assert a["global_rank"] == 4 and a["class_rank"] == 2 and a["crack_background_ahead"] == 1
    assert attribute(a, 2, .001, False)["reason"] == "pair_topk"
    assert attribute(b, 2, .001, False)["reason"] == "anchor_topk"
    assert attribute(a, "raw", .5, False)["reason"] == "wrong_class"
    assert attribute(b, "raw", .5, False)["reason"] == "low_confidence"
    image = res.sweep.ImageDetections.from_record(dict(classes=[0], scores=[.4], gt_classes=[0, 0],
        gt_sizes=[5, 5], iou=[[1.], [.8]]), .5)
    tp = image.match(image.scores > .001)[0]
    assert tp == {0}
    conflict = attribute(b, "raw", .001, 1 in tp)
    assert conflict["covered"] and conflict["reason"] == "match_conflict"


def test_cache_keys():
    from yolo_detector.scripts.diagnose_dual_bn import cache_settings
    keys = {res.sweep.fingerprint(cache_settings(dict(checkpoint_sha256=ckpt), mode, dict(mean=m), [300, cap]))
            for ckpt in ("a", "b") for mode in ("A", "C") for m in (1, 2) for cap in ("raw", 1000)}
    assert len(keys) == 16
