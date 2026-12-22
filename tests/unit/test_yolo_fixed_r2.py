from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.scripts import eval_resolution, final_experiments as final
from yolo_detector.scripts.eval_sampling_scale import scale_offsets
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.yolo.sfs import DynamicMixedSFS


@pytest.mark.parametrize("name,snake", [
    ("r2_snake100_spiral025", 1.0),
    ("r2_snake050_spiral025", 0.5),
])
def test_fixed_r2_config_forward_and_checkpoint(tmp_path, name, snake):
    original, cfg = final.config(final.R2), final.config(name)
    assert cfg == dict(original, model=f"yolo_detector/configs/models/yolo26_{name}.yaml",
                       name=name, experiment=name)
    assert cfg["exist_ok"] is False
    assert cfg["train"]["pretrained"] == "checkpoints/weights/yolo26n.pt"
    yaml = final.sweep.load_yaml(original["model"])
    yaml["head"][12][3].extend([snake, .25])
    assert yaml == final.sweep.load_yaml(cfg["model"])
    assert eval_resolution.MODELS[name] == name
    torch.manual_seed(42)
    ref = load_yolo(original["model"]).model
    torch.manual_seed(42)
    wrapper = load_yolo(cfg["model"])
    model = wrapper.model
    torch.testing.assert_close(ref.state_dict(), model.state_dict(), rtol=0, atol=0)
    layer = model.model[23]
    module = layer.snake_sfs
    assert layer.alpha.item() == 0
    assert (module.snake_scale, module.spiral_scale) == (snake, .25)
    with torch.no_grad():
        module.shared_offsets_residual.normal_()
        module.step_offsets.bias.fill_(.3)
        layer.alpha.fill_(.25)
    base = ref.model[23].snake_sfs
    base.load_state_dict(module.state_dict())
    query = torch.randn(2, 32, 64)
    expected = scale_offsets(base.offsets_in_key_pixels(query, torch.float32), 6, snake, .25)
    for training in (True, False):
        module.train(training)
        assert torch.equal(module.offsets_in_key_pixels(query, torch.float32), expected)
    module.train()
    # More than 1024 positions exercise the training checkpoint path.
    out = layer([torch.randn(2, 64, 16, 18), torch.randn(2, 64, 32, 36), torch.randn(2, 128, 32, 36)])
    out.backward(torch.randn_like(out))
    for param in (module.step_offsets.weight, module.shared_offsets_residual, module.router.logits.weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0

    path = tmp_path / name / "weights/best.pt"
    path.parent.mkdir(parents=True)
    wrapper.save(path)
    info = final.checkpoint(SimpleNamespace(runs=tmp_path), name, 0)
    loaded = load_yolo(info["path"]).model.eval()
    sampler = loaded.model[23].snake_sfs
    assert (sampler.snake_scale, sampler.spiral_scale) == (snake, .25)
    with torch.inference_mode():
        assert torch.isfinite(loaded(torch.randn(1, 3, 96, 96))[0]).all()
    # A same-shape original checkpoint in the new directory must be rejected.
    layer.snake_sfs.spiral_scale = 1.
    wrapper.save(path)
    with pytest.raises(ValueError, match="Sampling scales"):
        final.checkpoint(SimpleNamespace(runs=tmp_path), name, 0)


@torch.no_grad()
def test_legacy_r2_checkpoint(tmp_path):
    wrapper = load_yolo(final.config(final.R2)["model"])
    layer = wrapper.model.model[23]
    layer.alpha.fill_(.5)
    module = layer.snake_sfs
    assert (module.snake_scale, module.spiral_scale) == (1., 1.)
    image = torch.randn(1, 3, 96, 96)
    path = tmp_path / "original.pt"
    wrapper.save(path)
    expected = load_yolo(path).model.eval()(image)
    del module.snake_scale, module.spiral_scale
    wrapper.save(tmp_path / "legacy.pt")
    legacy = load_yolo(tmp_path / "legacy.pt").model.eval()
    torch.testing.assert_close(legacy(image), expected, rtol=0, atol=0)


@pytest.mark.parametrize("bad", [0., -1., float("inf"), float("nan")])
def test_reject_invalid_scales(bad):
    for key in ("snake_scale", "spiral_scale"):
        with pytest.raises(ValueError, match="Sampling scales"):
            DynamicMixedSFS(64, 64, **{key: bad})


def test_unified_val(tmp_path, monkeypatch):
    import csv

    import cv2
    import numpy as np

    from yolo_detector.dataset_config import write_data_yaml

    monkeypatch.setattr("ultralytics.data.utils.check_font", lambda *_: None)
    for folder in ("images/val", "labels/val"):
        (tmp_path / folder).mkdir(parents=True)
    for name in ("H8_50", "other"):
        cv2.imwrite(str(tmp_path / f"images/val/{name}.jpg"), np.full((60, 80, 3), 120, np.uint8))
        (tmp_path / f"labels/val/{name}.txt").write_text("0 .5 .5 .2 .2")
    write_data_yaml(tmp_path)
    for name in (final.R2, *final.R2_VARIANTS):
        wrapper = load_yolo(final.config(name)["model"])
        wrapper.model.names = dict(enumerate(final.sweep.CLASS_NAMES))
        path = tmp_path / name / "weights/best.pt"
        path.parent.mkdir(parents=True)
        wrapper.save(path)
    out = eval_resolution.main(["--models", "r2", *final.R2_VARIANTS, "--imgsz", "96", "--device", "cpu",
                                "--data", str(tmp_path / "data.yaml"), "--runs", str(tmp_path),
                                "--output", str(tmp_path / "reports")])
    with (out / "sampling_summary.csv").open() as f:
        radii = {(r["model"], r["branch"]): float(r["mean_px"]) for r in csv.DictReader(f) if r["subset"] == "val"}
    expected = {final.FIXED_R2[0]: (1., .25), final.FIXED_R2[1]: (.5, .25),
                final.SELF_R2: (1., 1.), final.DUAL_R2: (1., 1.), final.SEPARATE_BN_R2: (1., 1.)}
    assert set(expected) == set(final.R2_VARIANTS)
    for name, (snake, spiral) in expected.items():
        assert radii[name, "snake"] == pytest.approx(radii["r2", "snake"] * snake)
        assert radii[name, "spiral"] == pytest.approx(radii["r2", "spiral"] * spiral)
        assert (out / f"sampling_trends_{name}.png").is_file()
