import csv
from collections import defaultdict

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")
pytest.importorskip("sklearn")
from yolo_detector.dataset_config import write_data_yaml
from yolo_detector.scripts import diagnose_cls_features as cli
from yolo_detector.scripts.final_experiments import config
from yolo_detector.yolo import cls_probe as stats


def wrapper():
    obj = cli.da.load_yolo(config("p2_mapped")["model"])
    obj.model.names = dict(enumerate(cli.NAMES))
    return obj


@torch.inference_mode()
def test_native_alignment():
    model = wrapper().model.float().eval()
    head = model.model[-1]
    with cli.feature_hooks(head) as features:
        raw = model(torch.rand(1, 3, 128, 128))[1]
        for branch in cli.da.BRANCHES:
            offset = 0
            for k, level in enumerate(cli.LEVELS):
                t = features[branch, level]
                n = t.shape[2]*t.shape[3]
                ids = torch.tensor([0, 3, n-1])
                x = torch.from_numpy(cli.vectors(t, ids))
                conv = getattr(head, branch)["cls_head"][k][-1]
                logits = torch.nn.functional.linear(x, conv.weight.flatten(1), conv.bias)
                torch.testing.assert_close(logits, raw[branch]["scores"][0, :, offset+ids].T)
                torch.testing.assert_close(features["neck"][k], raw[branch]["feats"][k])
                offset += n
            assert offset == raw[branch]["scores"].shape[-1]
    assert not head._forward_pre_hooks and not conv._forward_pre_hooks


def test_background_and_low():
    n = 85
    scores = torch.zeros(1, n, 3)
    scores[0, 4, 0] = .9
    boxes = torch.zeros(1, n, 4)
    boxes[0, :2] = torch.tensor([4., 4., 5., 5.])
    boxes[0, 2] = torch.tensor([4., 4., 4.5, 4.5])
    anchors = torch.full((n, 2), 16.)
    anchors[3] = 4.5
    anchors[5] = 30
    fg = torch.zeros(1, n, dtype=torch.bool)
    fg[0, 0] = True
    obs = dict(inputs=(scores, boxes, anchors, torch.zeros(1,1,1), boxes[:, :1], torch.ones(1,1,1)),
               output=(None, None, torch.zeros_like(scores), fg, torch.zeros_like(fg)))
    f = dict(gt=np.array([[0, 4, 4, 5, 5]]), valid=(0, 0, 24, 24))
    rows = list(cli.sample_points(obs, f, 32, np.random.default_rng(0), 100, .01))[0][2]
    assert [r["anchor"] for r in rows[:4]] == [0, 1, 4, 6]
    assert [r["group"] for r in rows[:4]] == ["small_crack", "low_unassigned", "hard_background", "background"]
    assert rows[0]["low_crack"] and rows[0]["foreground"] and rows[0]["target_score"] == 0


def test_fit_no_leakage_and_empty(tmp_path, monkeypatch):
    rows = [dict(label=label, foreground=label != stats.BG, split=split, bucket="small",
                 image_id=name, crack_conf=.005, low_crack=False, group=label)
            for name, split in [("a","train"), ("H8_50.jpg","val"), ("b","val")]
            for label in ("Crack", stats.BG, "Water stain") for _ in range(2)]
    rows[6].update(low_crack=True, crack_bucket="small", crack_gt=1, anchor=10, crack_iou=.75, target_score=.9)
    x = np.arange(54, dtype=float).reshape(18, 3)
    seen = []
    for cls in (stats.StandardScaler, stats.PCA, stats.LogisticRegression):
        original = cls.fit
        def watch(self, data, *args, _fit=original, **kwargs):
            seen.append((type(self).__name__, data.copy()))
            return _fit(self, data, *args, **kwargs)
        monkeypatch.setattr(cls, "fit", watch)
    tag = dict(model="m", imgsz=960, level="P2", branch="one2one")
    for i in range(2):
        tables = defaultdict(list)
        stats.analyze(rows, dict(neck=x, cls=x), tag, tables, tmp_path/"p.png", 0)
        assert len(tables["linear_probe"]) == 32
        assert len(tables["low_confidence_analysis"]) == 2
        assert tables["low_confidence_analysis"][0]["nearest"] == ("Crack" if i else "Background")
        if not i:
            reference = list(seen)
            x[6:] *= -100
            seen.clear()
    for (name, a), (name2, b) in zip(reference, seen, strict=True):
        assert name == name2 and len(b) <= 6
        np.testing.assert_array_equal(a, b)
    empty = defaultdict(list)
    stats.analyze([], {"neck": np.empty((0, 64))}, tag, empty, tmp_path/"empty.png", 0)
    assert all(r["status"] == "no_train_features" for r in empty["linear_probe"])
    assert stats.evaluate(None, x, [])["roc_auc"] is None


def test_cli_smoke(tmp_path):
    import cv2
    for split, name in (("train", "a"), ("val", "H8_50"), ("val", "b")):
        for folder in ("images", "labels"):
            (tmp_path/folder/split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path/f"images/{split}/{name}.jpg"), np.full((64, 80, 3), 120, np.uint8))
        (tmp_path/f"labels/{split}/{name}.txt").write_text("" if name == "b" else "0 .5 .5 .3 .3")
    write_data_yaml(tmp_path)
    data = str(tmp_path/"data.yaml")
    path = tmp_path/"best.pt"
    wrapper().save(path)
    args = cli.parse(["--data", data, "--train-data", data])
    assert args.imgsz == [960, 1536] and len(args.checkpoint) == 2
    out = cli.main(["--device", "cpu", "--data", data, "--train-data", data,
                    "--checkpoint", "demo", str(path), "--imgsz", "128", "--output", str(tmp_path)])
    assert len(list((out/"features").glob("*.npz"))) == 8
    with (out/"sample_metadata.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["split"] for r in rows} == {"train", "val"}
    assert any(r["foreground"] == "True" for r in rows)
    for file in {r["file"] for r in rows}:
        with np.load(out/file) as data_file:
            assert len(data_file["neck"]) == len(data_file["cls"]) == sum(r["file"] == file for r in rows)
    (tmp_path/"images/train/a.jpg").rename(tmp_path/"images/train/b.jpg")
    with pytest.raises(RuntimeError, match="overlap"):
        cli.da.split_paths(args)
