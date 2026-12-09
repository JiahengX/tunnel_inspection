from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from yolo_detector.yolo.lfp import LFP, haar_dwt, haar_idwt
from yolo_detector.yolo.model_loader import HISTORICAL_RUN_NAMES, load_yolo, resolve_run_checkpoint
from yolo_detector.yolo.trainer import ROOT, load_yaml


MODEL = ROOT / "yolo_detector/configs/models/yolo26_p2_mapped_lfp.yaml"
EXPERIMENT = ROOT / "yolo_detector/configs/experiments/p2_mapped_lfp.yaml"
P2_MAPPED_LFP_3SCALE_MODEL = MODEL.with_name("yolo26_p2_mapped_lfp_3scale.yaml")
P2_MAPPED_LFP_3SCALE_EXPERIMENT = EXPERIMENT.with_name("p2_mapped_lfp_3scale.yaml")
BASELINE_LFP_MODEL = MODEL.with_name("yolo26_lfp.yaml")
BASELINE_LFP_EXPERIMENT = EXPERIMENT.with_name("baseline_lfp.yaml")


@pytest.mark.parametrize("height,width", [(8, 10), (7, 10), (8, 9), (7, 9), (1, 1)])
def test_haar_reconstruction(height, width):
    x = torch.randn(2, 3, height, width, dtype=torch.float64, requires_grad=True)
    ll, high = haar_dwt(x)
    assert high.shape == (2, 3, 3, (height + 1) // 2, (width + 1) // 2)
    restored = haar_idwt(ll, high, (height, width))
    torch.testing.assert_close(restored, x, rtol=0, atol=1e-14)
    restored.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_haar_reference_band_order():
    x = torch.tensor([[[[1.0, 2.0], [4.0, 8.0]], [[2.0, 6.0], [1.0, 3.0]]]])
    ll, high = haar_dwt(x)
    torch.testing.assert_close(ll.flatten(), torch.tensor([7.5, 6.0]))
    torch.testing.assert_close(high.flatten(), torch.tensor([-4.5, -2.5, 1.5, 2.0, -3.0, -1.0]))


def test_haar_matches_wavelets_reference():
    pywt = pytest.importorskip("pywt")
    x = torch.randn(2, 3, 7, 9)
    expected_ll, expected_high = pywt.dwt2(x.numpy(), wavelet="haar", mode="zero")
    actual_ll, actual_high = haar_dwt(x)
    torch.testing.assert_close(actual_ll, torch.from_numpy(expected_ll), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        actual_high, torch.stack([torch.from_numpy(band) for band in expected_high], dim=2),
        rtol=1e-5, atol=1e-6,
    )


def test_gaussian_gate_and_subband_isolation():
    layer = LFP()
    assert layer.gaussian.sigma.item() == 1.0
    assert layer.gate == 0.5
    with torch.no_grad():
        layer.attention.conv.weight.zero_()  # Attention is 0.5 everywhere.
    ll = torch.zeros(1, 2, 3, 3)
    high = torch.zeros(1, 2, 3, 3, 3)
    high[0, 0, 1, 1, 1] = 1.0  # Exactly 0.5 after attention, so it passes unchanged.
    high[0, 1, 2, 1, 1] = 0.5  # 0.25 after attention, so it is smoothed.
    _, filtered = haar_dwt(layer(haar_idwt(ll, high, (6, 6))))
    axis = torch.tensor([-0.5, 0, -0.5]).exp()
    kernel = (axis[:, None] * axis[None, :]) / axis.sum().square()
    torch.testing.assert_close(filtered[0, 1, 2], kernel * 0.25)
    torch.testing.assert_close(filtered[0, 0, 1, 1, 1], torch.tensor(0.5))
    torch.testing.assert_close(filtered[0, 0, 1, 0, 0], kernel[0, 0] * 0.5)
    assert torch.count_nonzero(filtered[0, :, 0]) == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_lfp_autocast_and_gradients_on_odd_shape(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    layer = LFP().to(device)
    x = (torch.randn(2, 4, 15, 17, device=device) * 0.1).to(dtype).requires_grad_()
    with torch.autocast(device_type=device, dtype=dtype):
        y = layer(x)
        loss = y.float().square().mean()
    assert y.shape == x.shape and y.dtype == x.dtype
    loss.backward()
    for grad in (x.grad, *(p.grad for p in layer.parameters())):
        assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)


def test_lfp_experiment_matches_p2_mapped():
    mapped = load_yaml(EXPERIMENT.with_name("p2_mapped.yaml"))
    lfp = load_yaml(EXPERIMENT)
    assert lfp["name"] == "p2_mapped_lfp" and lfp["exist_ok"] is False
    assert lfp["model"] == str(MODEL.relative_to(ROOT))
    assert lfp["data"] == mapped["data"]
    assert lfp["train"] == {"seed": 0, **mapped["train"]}
    assert lfp["weight_mapping"]["source_sha256"] == mapped["weight_mapping"]["source_sha256"]
    assert lfp["weight_mapping"]["layers"] == {
        **{index: index for index in range(11)},
        **{index: index + 4 for index in range(11, 17)},
        17: 27, 19: 29, 20: 30, 22: 32,
    }
    assert lfp["weight_mapping"]["detect"] == {
        "source_layer": 23, "target_layer": 33, "branches": {0: 1, 1: 2, 2: 3},
    }
    p2, lfp_model = load_yaml(MODEL.with_name("yolo26_p2.yaml")), load_yaml(MODEL)
    assert p2["backbone"] == lfp_model["backbone"]
    assert p2["head"][-1][1:] == lfp_model["head"][-1][1:]


def test_three_scale_lfp_only_removes_p2_purification():
    parent = load_yaml(MODEL)
    three_scale = load_yaml(P2_MAPPED_LFP_3SCALE_MODEL)
    assert {key: value for key, value in parent.items() if key != "head"} == {
        key: value for key, value in three_scale.items() if key != "head"
    }
    assert parent["head"][0] == [2, 1, "LFP", []]

    def remap(index):
        if index == 11:
            return 2
        return index - 1 if index > 11 else index

    expected_head = []
    for inputs, repeats, module, args in parent["head"][1:]:
        sources = [remap(index) for index in inputs] if isinstance(inputs, list) else remap(inputs)
        expected_head.append([sources, repeats, module, args])
    assert three_scale["head"] == expected_head
    assert three_scale["head"][21 - 11] == [[-1, 2], 1, "Concat", [1]]


def test_three_scale_lfp_reuses_p2_mapped_lfp_training_and_checkpoint():
    parent = load_yaml(EXPERIMENT)
    three_scale = load_yaml(P2_MAPPED_LFP_3SCALE_EXPERIMENT)
    assert three_scale["model"] == str(P2_MAPPED_LFP_3SCALE_MODEL.relative_to(ROOT))
    assert three_scale["data"] == parent["data"] and three_scale["project"] == parent["project"]
    assert three_scale["name"] == "p2_mapped_lfp_3scale" and three_scale["exist_ok"] is False
    assert three_scale["train"] == {**parent["train"], "deterministic": True}
    assert three_scale["weight_mapping"]["source_sha256"] == parent["weight_mapping"]["source_sha256"]
    assert three_scale["weight_mapping"]["layers"] == {
        **{index: index for index in range(11)},
        **{index: index + 3 for index in range(11, 17)},
        17: 26, 19: 28, 20: 29, 22: 31,
    }
    assert three_scale["weight_mapping"]["detect"] == {
        "source_layer": 23, "target_layer": 32, "branches": {0: 1, 1: 2, 2: 3},
    }


@pytest.mark.parametrize("model_config", [MODEL, P2_MAPPED_LFP_3SCALE_MODEL])
def test_renamed_lfp_checkpoint_loads_from_historical_run(tmp_path, model_config):
    pytest.importorskip("ultralytics")
    current_name = model_config.stem.removeprefix("yolo26_")
    historical_name = HISTORICAL_RUN_NAMES[current_name]
    old_yaml = tmp_path / f"yolo26_{historical_name}.yaml"
    old_yaml.write_bytes(model_config.read_bytes())
    historical = tmp_path / historical_name / "weights" / "best.pt"
    historical.parent.mkdir(parents=True)
    model = load_yolo(old_yaml)
    model.save(historical)
    old_yaml.unlink()

    current = tmp_path / current_name / "weights" / historical.name
    assert resolve_run_checkpoint(current) == historical
    assert resolve_run_checkpoint(current.with_name("last.pt")) == current.with_name("last.pt")
    assert load_yolo(current).model.stride.tolist() == [4, 8, 16, 32]

    current.parent.mkdir(parents=True)
    current.touch()
    assert resolve_run_checkpoint(current) == current
    assert resolve_run_checkpoint(historical) == historical


@pytest.mark.parametrize(
    "model_path,lateral_sources,detect_inputs",
    [
        (MODEL, [2, 4, 6, 10], [23, 26, 29, 32]),
        (P2_MAPPED_LFP_3SCALE_MODEL, [4, 6, 10], [22, 25, 28, 31]),
    ],
    ids=["four-lfp-laterals", "three-lfp-laterals"],
)
def test_lfp_model_full_resolution_and_gradients(model_path, lateral_sources, detect_inputs):
    pytest.importorskip("ultralytics")
    model = load_yolo(model_path).model.eval()
    layers = model.model
    laterals = [layer for layer in layers if isinstance(layer, LFP)]
    assert [layer.f for layer in laterals] == lateral_sources
    assert len({layer.gaussian.sigma.data_ptr() for layer in laterals}) == len(lateral_sources)
    p5_lateral = 10 + len(lateral_sources)
    assert layers[p5_lateral + 1].f == p5_lateral and layers[-3].f == [-1, p5_lateral]
    detect = layers[-1]
    assert detect.f == detect_inputs
    assert model.stride.tolist() == [4, 8, 16, 32]
    for family in (detect.cv3, detect.one2one_cv3):
        assert all(branch[0][1].conv.out_channels == 32 for branch in family)

    lateral_shapes = []
    detect_shapes = []
    handles = [
        layer.register_forward_hook(
            lambda _, inputs, output: lateral_shapes.append((tuple(inputs[0].shape), tuple(output.shape)))
        )
        for layer in laterals
    ]
    handles.append(
        detect.register_forward_pre_hook(
            lambda _, inputs: detect_shapes.extend(tuple(feature.shape) for feature in inputs[0])
        )
    )
    with torch.inference_mode():
        predictions, _ = model(torch.zeros(1, 3, 960, 960))
    for handle in handles:
        handle.remove()
    assert torch.isfinite(predictions).all()
    backbone_shapes = {
        2: (1, 64, 240, 240), 4: (1, 128, 120, 120), 6: (1, 128, 60, 60), 10: (1, 256, 30, 30),
    }
    assert lateral_shapes == [(backbone_shapes[index], backbone_shapes[index]) for index in lateral_sources]
    assert detect_shapes == [
        (1, 32, 240, 240), (1, 64, 120, 120), (1, 128, 60, 60), (1, 256, 30, 30),
    ]

    model.train()
    # P5 needs at least two wavelet positions for sigma to affect smoothing.
    raw = model(torch.randn(2, 3, 128, 128, generator=torch.Generator().manual_seed(0)))
    (raw["one2many"]["boxes"].square().mean() + raw["one2many"]["scores"].square().mean()).backward()
    for layer in laterals:
        for parameter in layer.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad)


def test_lfp_checkpoint_reloads_for_evaluation(tmp_path):
    pytest.importorskip("ultralytics")
    from yolo_detector.yolo.evaluator import YOLOEvaluator

    checkpoint = tmp_path / "lfp.pt"
    load_yolo(MODEL).save(checkpoint)
    model = YOLOEvaluator(model_path=checkpoint).model.model.eval()
    assert all(isinstance(layer, LFP) for layer in model.model[11:15])
    with torch.inference_mode():
        predictions, _ = model(torch.zeros(1, 3, 64, 64))
    assert torch.isfinite(predictions).all()


def test_baseline_lfp_experiment_keeps_baseline_training_settings():
    baseline = load_yaml(BASELINE_LFP_EXPERIMENT.with_name("baseline.yaml"))
    lfp = load_yaml(BASELINE_LFP_EXPERIMENT)
    assert lfp["model"] == str(BASELINE_LFP_MODEL.relative_to(ROOT))
    assert lfp["data"] == baseline["data"] and lfp["project"] == baseline["project"]
    assert lfp["name"] == "baseline_lfp" and lfp["exist_ok"] is False
    assert lfp["train"] == {
        **baseline["train"], "pretrained": baseline["model"], "seed": 0, "deterministic": True,
    }
    assert lfp["weight_mapping"]["layers"] == {
        **{index: index for index in range(11)},
        **{index: index + 3 for index in range(11, 23)},
    }
    assert lfp["weight_mapping"]["detect"] == {
        "source_layer": 23, "target_layer": 26, "branches": {0: 0, 1: 1, 2: 2},
    }


def test_baseline_lfp_full_resolution_and_gradients():
    pytest.importorskip("ultralytics")
    model = load_yolo(BASELINE_LFP_MODEL).model.eval()
    layers = model.model
    assert len(layers) == 27
    assert [layer.f for layer in layers[:11]] == [-1] * 11
    assert [layer.f for layer in layers[11:]] == [
        4, 6, 10, 13, [-1, 12], -1, -1, [-1, 11],
        -1, -1, [-1, 16], -1, -1, [-1, 13], -1, [19, 22, 25],
    ]
    laterals = layers[11:14]
    assert all(isinstance(layer, LFP) and layer.gate == 0.5 for layer in laterals)
    assert all(layer.gaussian.sigma.item() == 1.0 and layer.gaussian.sigma.requires_grad for layer in laterals)
    assert len({layer.gaussian.sigma.data_ptr() for layer in laterals}) == 3
    assert model.stride.tolist() == [8, 16, 32]
    for family in (layers[26].cv3, layers[26].one2one_cv3):
        assert all(branch[0][1].conv.out_channels == 64 for branch in family)

    lateral_shapes = []
    detect_shapes = []
    handles = [
        layer.register_forward_hook(
            lambda _, inputs, output: lateral_shapes.append((tuple(inputs[0].shape), tuple(output.shape)))
        )
        for layer in laterals
    ]
    handles.append(layers[26].register_forward_pre_hook(
        lambda _, inputs: detect_shapes.extend(tuple(feature.shape) for feature in inputs[0])
    ))
    with torch.inference_mode():
        predictions, _ = model(torch.zeros(1, 3, 960, 960))
    for handle in handles:
        handle.remove()
    assert torch.isfinite(predictions).all()
    assert lateral_shapes == [(shape, shape) for shape in (
        (1, 128, 120, 120), (1, 128, 60, 60), (1, 256, 30, 30),
    )]
    assert detect_shapes == [(1, 64, 120, 120), (1, 128, 60, 60), (1, 256, 30, 30)]

    model.train()
    generator = torch.Generator().manual_seed(0)
    raw = model(torch.randn(2, 3, 128, 128, generator=generator))["one2many"]
    (raw["boxes"].square().mean() + raw["scores"].square().mean()).backward()
    for layer in laterals:
        for parameter in layer.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad)
