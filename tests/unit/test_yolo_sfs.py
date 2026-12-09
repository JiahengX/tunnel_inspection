from __future__ import annotations

from copy import deepcopy
import math

import pytest

torch = pytest.importorskip("torch")

from yolo_detector.yolo.evaluator import YOLOEvaluator
from yolo_detector.yolo.lfp import LFP
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.trainer import ROOT, load_yaml
from yolo_detector.yolo.yolo.sfs import SFS, generate_structured_grid, query_centers, sample_points

MODELS = ROOT / "yolo_detector/configs/models"
EXPERIMENTS = ROOT / "yolo_detector/configs/experiments"


def test_spiral_and_rectangular_grid_centers():
    spiral = generate_structured_grid(8, 4)
    assert spiral.shape == (8, 1, 4, 2)
    torch.testing.assert_close(spiral[0, 0], torch.tensor([[1., 0.], [0., 2.], [-3., 0.], [0., -4.]]))
    torch.testing.assert_close(spiral[1, 0, 0], torch.full((2,), math.sqrt(0.5)))
    centers = query_centers(2, 4, device=torch.device("cpu"), dtype=torch.float32)
    torch.testing.assert_close(centers[[0, 3, 4, 7]], torch.tensor([
        [0.125, 0.25], [0.875, 0.25], [0.125, 0.75], [0.875, 0.75],
    ]))


def test_sampling_bilinear_boundaries_and_differentiability():
    value = torch.tensor([[[[[1., 2., 3.], [4., 5., 6.]]]]], requires_grad=True)
    centers = torch.tensor([[1 / 3, 0.5], [0., 0.25]], requires_grad=True)
    offsets = torch.zeros(1, 1, 2, requires_grad=True)
    weights = torch.ones(1, 2, 1, 1, requires_grad=True)
    actual = sample_points(value, centers, offsets, weights)
    torch.testing.assert_close(actual.flatten(), torch.tensor([3., 0.5]))
    actual.sum().backward()
    for variable in (value, centers, offsets, weights):
        assert variable.grad is not None and torch.count_nonzero(variable.grad)


def test_attention_is_normalized_and_chunking_preserves_values_and_gradients():
    torch.manual_seed(20)
    chunked = SFS(16, 32, chunk_size=10).train()
    whole = deepcopy(chunked)
    whole.chunk_size = 1000
    query = torch.randn(2, 16, 7, 9)
    key = torch.randn(2, 32, 4, 5)
    decoded = chunked.point_weights(torch.randn(2, 63, 16), torch.float32)
    torch.testing.assert_close(decoded, torch.full((2, 63, 8, 4), 0.25))
    assert torch.equal(chunked.shared_offsets_residual, torch.zeros(8, 4, 2))
    probe = torch.randn_like(query)
    result, reference = chunked([key, query]), whole([key, query])
    assert result.shape == query.shape
    torch.testing.assert_close(result, reference)
    (result * probe).mean().backward()
    (reference * probe).mean().backward()
    for left, right in zip(chunked.parameters(), whole.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=1e-4)
    assert torch.count_nonzero(chunked.shared_offsets_residual.grad)
    assert torch.count_nonzero(chunked.attention_weights.weight.grad)


@pytest.mark.parametrize("device,dtype", [("cpu", torch.bfloat16), ("cuda", torch.float16)])
def test_sfs_amp_backprop(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    module = SFS(16, 32, chunk_size=12).to(device).train()
    query = torch.randn(2, 16, 9, 7, device=device, requires_grad=True)
    key = torch.randn(2, 32, 4, 3, device=device, requires_grad=True)
    with torch.autocast(device_type=device, dtype=dtype):
        result = module([key, query])
    (result.float() * torch.randn_like(query)).mean().backward()
    assert result.shape == query.shape and torch.isfinite(result).all()
    for variable in (query, key, module.shared_offsets_residual, module.attention_weights.weight):
        grad = variable.grad
        assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)


def test_experiments_use_common_weights_and_baseline_settings():
    baseline = load_yaml(EXPERIMENTS / "baseline.yaml")
    sfs = load_yaml(EXPERIMENTS / "baseline_sfs.yaml")
    joint = load_yaml(EXPERIMENTS / "baseline_lfp_sfs.yaml")
    expected_train = {**baseline["train"], "seed": 0, "deterministic": True, "pretrained": baseline["model"]}
    assert sfs["train"] == joint["train"] == expected_train
    assert sfs["data"] == joint["data"] == baseline["data"]
    assert sfs["name"] == "baseline_sfs" and joint["name"] == "baseline_lfp_sfs"
    assert sfs["exist_ok"] is joint["exist_ok"] is False
    plain_map, joint_map = sfs["weight_mapping"], joint["weight_mapping"]
    assert plain_map["source_sha256"] == joint_map["source_sha256"]
    assert joint_map["layers"] == {
        source: index if index <= 10 else index + 3 for source, index in plain_map["layers"].items()
    }
    assert plain_map["detect"] == {"source_layer": 23, "target_layer": 21, "branches": {0: 0, 1: 1, 2: 2}}
    assert joint_map["detect"] == {**plain_map["detect"], "target_layer": 24}


@pytest.mark.parametrize("with_lfp", [False, True])
def test_sfs_graph_and_gradients(with_lfp):
    pytest.importorskip("ultralytics")
    model = load_yolo(MODELS / ("yolo26_lfp_sfs.yaml" if with_lfp else "yolo26_sfs.yaml")).model.eval()
    layers = model.model
    shift = 3 if with_lfp else 0
    assert [layer.f for layer in layers if isinstance(layer, LFP)] == ([4, 6, 10] if with_lfp else [])
    assert [layer.f for layer in layers if isinstance(layer, SFS)] == (
        [[13, 12], [15, 11]] if with_lfp else [[10, 6], [12, 4]]
    )
    assert layers[19 + shift].f == [-1, 13 if with_lfp else 10]
    detect = layers[-1]
    assert detect.f == [14 + shift, 17 + shift, 20 + shift]
    assert model.stride.tolist() == [8, 16, 32]
    for family in (detect.cv3, detect.one2one_cv3):
        assert all(branch[0][1].conv.out_channels == 64 for branch in family)
    sfs_shapes, detect_shapes = [], []
    handles = [
        layers[index + shift].register_forward_hook(
            lambda _, args, output: sfs_shapes.append([tuple(x.shape) for x in (*args[0], output)])
        )
        for index in (11, 13)
    ]
    handles.append(detect.register_forward_pre_hook(lambda _, args: detect_shapes.extend(tuple(x.shape) for x in args[0])))
    with torch.inference_mode():
        output, _ = model(torch.zeros(1, 3, 960, 960))
    for handle in handles:
        handle.remove()
    assert torch.isfinite(output).all()
    assert sfs_shapes == [
        [(1, 256, 30, 30), (1, 128, 60, 60), (1, 128, 60, 60)],
        [(1, 128, 60, 60), (1, 128, 120, 120), (1, 128, 120, 120)],
    ]
    assert detect_shapes == [(1, 64, 120, 120), (1, 128, 60, 60), (1, 256, 30, 30)]
    model.train()
    prediction = model(torch.randn(2, 3, 128, 128))["one2many"]
    (prediction["boxes"].square().mean() + prediction["scores"].square().mean()).backward()
    for module in layers:
        if isinstance(module, SFS):
            grad = module.shared_offsets_residual.grad
            assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)


def test_parser_scales_both_inputs_and_checkpoint_roundtrip(tmp_path):
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel

    path = MODELS / "yolo26_sfs.yaml"
    yolo = load_yolo(path)
    config = load_yaml(path)
    config["scale"] = "s"
    scaled = DetectionModel(config, verbose=False)
    first = scaled.model[11]
    assert (first.query_conv[0].in_channels, first.key_projection.in_channels) == (256, 512)
    checkpoint = tmp_path / "sfs.pt"
    yolo.save(checkpoint)
    loaded = YOLOEvaluator(model_path=checkpoint).model.model.eval()
    for index in (11, 13):
        assert torch.equal(yolo.model.model[index].offset_base, loaded.model[index].offset_base)
    with torch.inference_mode():
        result, _ = loaded(torch.zeros(1, 3, 64, 64))
    assert torch.isfinite(result).all()
