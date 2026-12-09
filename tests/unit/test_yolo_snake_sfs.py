from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.trainer import ROOT, load_yaml
from yolo_detector.yolo.yolo.sfs import SnakeSFS, sample_points


def test_zero_offsets_follow_assigned_directions_and_spacing():
    module = SnakeSFS(8, 8, spacing=1.5)
    offsets = module.offsets_in_key_pixels(torch.randn(2, 3, 8), torch.float32)
    assert offsets.shape == (2, 3, 8, 5, 2)
    assert module.directions == (0., 45., 90., 135.) * 2
    r = 2**-0.5
    expected = torch.tensor([[1., 0.], [r, r], [0., 1.], [-r, r]]).repeat(2, 1)
    expected = expected[:, None] * torch.arange(-2, 3)[None, :, None] * 1.5
    torch.testing.assert_close(offsets, expected.expand_as(offsets))
    assert torch.count_nonzero(offsets[..., module.center, :]) == 0


def test_normal_offsets_accumulate_outwards_per_query_and_head():
    layer = SnakeSFS(8, 8, max_step_offset=0.75)
    steps = torch.tensor([0.2, 0.3, -0.4, 0.5])
    with torch.no_grad():
        # Heads 0 and 4 point in the same direction, with different predictions.
        layer.step_offsets.weight[:4, 0] = (steps / 0.75).atanh()
        layer.step_offsets.weight[16:20, 0] = (-steps / 0.75).atanh()
    queries = torch.zeros(1, 2, 8)
    queries[0, 1, 0] = 1
    offsets = layer.offsets_in_key_pixels(queries, torch.float32)
    torch.testing.assert_close(offsets[0, 0], layer.offset_base)
    displacement = offsets[0, 1] - layer.offset_base
    expected = torch.tensor([0.5, 0.3, 0., -0.4, 0.1])
    torch.testing.assert_close(displacement[0, :, 1], expected)
    torch.testing.assert_close(displacement[4, :, 1], -expected)
    torch.testing.assert_close(displacement[:, :, 0], torch.zeros(8, 5))
    assert displacement.diff(dim=1).norm(dim=-1).max() <= 0.75

    even = SnakeSFS(8, 8, n_heads=2, n_points=4, directions=(90,))
    assert even.directions == (90, 90)
    torch.testing.assert_close(even.offset_base[0, :, 1], torch.tensor([-1., 0., 1., 2.]))


def test_rectangular_key_normalization_and_out_of_bounds():
    layer = SnakeSFS(1, 1, n_heads=1, n_points=3, directions=(0,))
    values = torch.tensor([[[[[1., 2., 3., 4.], [5., 6., 7., 8.]]]]])
    centers = torch.tensor([[0.125, 0.25], [0.5, 0.75]])
    query = torch.zeros(1, 2, 1)
    weights = torch.tensor([[[[1., 0., 0.]], [[0., 0., 1.]]]])
    actual = layer._sample_chunk(values, centers, query, weights)
    torch.testing.assert_close(actual.flatten(), torch.tensor([0., 7.5]))
    offsets = layer.offsets_in_key_pixels(query, torch.float32) / torch.tensor((4, 2))
    torch.testing.assert_close(actual, sample_points(values, centers, offsets, weights))


@pytest.mark.parametrize("device,dtype", [("cpu", torch.bfloat16), ("cuda", torch.float16)])
def test_snake_amp_gradients_and_chunk_parity(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    layer = SnakeSFS(16, 24, chunk_size=9).to(device).train()
    whole = deepcopy(layer)
    whole.chunk_size = 256
    query = torch.randn(2, 16, 7, 9, device=device, requires_grad=True)
    key = torch.randn(2, 24, 3, 5, device=device, requires_grad=True)
    with torch.autocast(device_type=device, dtype=dtype):
        actual = layer([key, query])
        expected = whole([key, query])
    assert actual.shape == query.shape
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    (actual.float() * torch.randn_like(query)).mean().backward()
    for value in (query, key, layer.step_offsets.weight, layer.attention_weights.weight):
        assert value.grad is not None and torch.isfinite(value.grad).all() and torch.count_nonzero(value.grad)


@pytest.mark.parametrize("variant", ["", "lfp_"])
def test_snake_yolo_graph_and_checkpoint(tmp_path, variant):
    pytest.importorskip("ultralytics")
    models = ROOT / "yolo_detector/configs/models"
    path = models / f"yolo26_{variant}snake_sfs.yaml"
    snake = load_yaml(path)
    spiral = load_yaml(models / f"yolo26_{variant}sfs.yaml")
    assert snake["backbone"] == spiral["backbone"]
    for original, replacement in zip(spiral["head"], snake["head"], strict=True):
        if original[2] == "SFS":
            assert replacement[:2] == original[:2] and replacement[2] == "SnakeSFS"
            assert replacement[3][:2] == original[3]
        else:
            assert replacement == original
    wrapper = load_yolo(path)
    model = wrapper.model
    layers = [layer for layer in model.model if isinstance(layer, SnakeSFS)]
    assert len(layers) == 2
    assert model.stride.tolist() == [8, 16, 32]
    assert [branch[0][1].conv.out_channels for branch in model.model[-1].cv3] == [64, 64, 64]
    model.train()
    output = model(torch.randn(2, 3, 128, 128))["one2many"]
    assert output["boxes"].shape == (2, 4, 336)
    assert output["scores"].shape == (2, 3, 336)
    (output["boxes"].square().mean() + output["scores"].square().mean()).backward()
    assert all(torch.count_nonzero(layer.step_offsets.weight.grad) for layer in layers)

    checkpoint = tmp_path / "snake.pt"
    wrapper.save(checkpoint)
    loaded = load_yolo(checkpoint).model.eval()
    for before, after in zip(layers, (layer for layer in loaded.model if isinstance(layer, SnakeSFS)), strict=True):
        assert torch.equal(before.offset_base, after.offset_base)
        assert torch.equal(before.offset_normals, after.offset_normals)
    with torch.inference_mode():
        prediction, _ = loaded(torch.zeros(1, 3, 96, 96))
    assert torch.isfinite(prediction).all()
