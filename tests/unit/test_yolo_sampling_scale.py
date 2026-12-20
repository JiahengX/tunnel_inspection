import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.dataset_config import write_data_yaml
from yolo_detector.scripts import eval_sampling_scale as scale
from yolo_detector.scripts.final_experiments import config
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.yolo.sfs import DynamicMixedSFS


def test_scales_and_interaction():
    args = scale.parse_args([])
    assert args.snake == args.spiral == [1., .75, .5, .25]
    assert args.batch == 1 and args.thresholds[:3] == [.001, .003, .005]
    assert set(scale.sweep.CONFIDENCE_THRESHOLDS) <= set(args.thresholds)
    for invalid in ("nan", "0", "-1"):
        with pytest.raises(SystemExit):
            scale.parse_args(["--snake", invalid])
    rows = [dict(snake=s, spiral=p, score=v) for s, p, v in
            [(1, 1, .2), (1, .5, .3), (.5, 1, .4), (.5, .5, .6), (.25, .5, .4)]]
    scale.contrasts(rows, (), ["score"])
    assert rows[3]["interaction_score"] == pytest.approx(.1)
    assert rows[3]["delta_score"] == pytest.approx(.4)
    assert rows[4]["interaction_score"] is None


def test_lookup_padding_overlap_and_outside():
    mask = np.array([[1, 2, 255], [3, 0, 1]])
    xy = np.array([[1, 2], [3, 2], [5, 2], [6, 5], [0, 0], [7, 2]])
    counts = scale.hit_counts(mask, xy, 1, [1, 2], np.array([4, 6]))
    assert counts == dict(hits=2, points=5, outside=2, ignored=1)


@torch.inference_mode()
def test_scaled_complete_vectors_and_restore():
    module = DynamicMixedSFS(64, 64, snake_heads=6, branch_aware=True, chunk_size=13).eval()
    module.shared_offsets_residual.fill_(.35)
    module.step_offsets.bias.fill_(.3)
    module.router.logits.weight.normal_()
    inputs = [torch.randn(2, 64, 4, 6), torch.randn(2, 64, 8, 12)]
    before = module(inputs)
    original = module.offsets_in_key_pixels
    query = torch.randn(2, 9, 64)
    offsets = original(query, torch.float32)
    with scale.ScaleObservation(1, 1, None).observe(module):
        assert torch.equal(before, module(inputs))
    with pytest.raises(RuntimeError, match="stop"):
        observer = scale.ScaleObservation(.25, .75, None)
        with observer.observe(module):
            scaled = observer.transform_offsets(module, offsets)
            assert torch.equal(scaled[:, :, :6], offsets[:, :, :6] * .25)
            assert torch.equal(scaled[:, :, 6:], offsets[:, :, 6:] * .75)
            assert not scaled[:, :, :6, 2].count_nonzero()
            assert not torch.equal(before, module(inputs))
            raise RuntimeError("stop")
    assert module.offsets_in_key_pixels == original
    assert not module.router._forward_hooks and not module._forward_pre_hooks
    assert torch.equal(before, module(inputs))


def test_native_scale_cli(tmp_path, monkeypatch):
    monkeypatch.setattr("ultralytics.data.utils.check_font", lambda *_: None)
    for folder in ("images/val", "labels/val"):
        (tmp_path / folder).mkdir(parents=True)
    for name in ("H8_50", "other"):
        scale.res.cv2.imwrite(str(tmp_path / f"images/val/{name}.jpg"), np.full((40, 80, 3), 100, np.uint8))
        (tmp_path / f"labels/val/{name}.txt").write_text("0 .5 .5 .025 .05")
        polygon = dict(label="Crack", points=[[39, 19], [41, 19], [41, 21], [39, 21]])
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(imageWidth=80, imageHeight=40, shapes=[polygon])))
    write_data_yaml(tmp_path)
    wrapper = load_yolo(config(scale.res.R2)["model"])
    wrapper.model.names = dict(enumerate(scale.sweep.CLASS_NAMES))
    with torch.no_grad():
        wrapper.model.model[23].alpha.fill_(.7)
        wrapper.model.model[23].snake_sfs.router.logits.weight.normal_()
        model = wrapper.model.eval()
        x = torch.rand(1, 3, 960, 960)
        original = model(x)[0]
        with scale.ScaleObservation(1., 1., tmp_path).observe(model):
            assert torch.equal(model(x)[0], original)
    path = tmp_path / scale.res.R2 / "weights/best.pt"
    path.parent.mkdir(parents=True)
    wrapper.save(path)
    digest = scale.sweep.sha256(path)
    args = ["--runs", str(tmp_path), "--data", str(tmp_path / "data.yaml"), "--mask-dir", str(tmp_path),
            "--output", str(tmp_path / "out"), "--batch", "2", "--device", "cpu", "--snake", "1", ".5",
            "--spiral", "1", ".25", "--threshold", ".22"]
    out = scale.main(args)
    settings = json.loads((out / "settings.json").read_text())
    assert len({r["cache"] for r in settings["runs"]}) == 4
    assert scale.sweep.sha256(path) == digest
    assert .22 in settings["thresholds"]
    assert len(json.loads((out / "summary.json").read_text())["summary"]) == 12
    assert len(list(out.glob("heatmaps_*.png"))) == 3
    assert (out / "case_0_H8_50.jpg").is_file()
    with (out / "sampling.csv").open() as f:
        sampling = list(csv.DictReader(f))
    assert len(sampling) == 16
    for row in sampling:
        assert 0 <= float(row["hit_rate"]) <= 1
        assert row["bucket"] == "small"
        radius = 9.6 if row["branch"] == "snake" else 24
        assert float(row["mean_px"]) == pytest.approx(radius * float(row[row["branch"]]), rel=.001)
    with (out / "regions.csv").open() as f:
        regions = list(csv.DictReader(f))
    assert any(r["region"] == "Crack" and r["hit_rate"] for r in regions)
    assert all(float(r["delta_gate"]) == 0 for r in regions if r["snake"] == r["spiral"] == "1.0")
