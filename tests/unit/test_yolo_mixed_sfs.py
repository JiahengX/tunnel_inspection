import csv
import json
import math
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from yolo_detector.dataset_config import CLASS_NAMES, write_data_yaml
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.router_stats import finish_router_epoch, start_router_epoch
from yolo_detector.yolo.trainer import ROOT, load_yaml
from yolo_detector.yolo.yolo.sfs import DynamicMixedSFS


def test_mixed_geometry_and_shared_spiral_offsets():
    layer = DynamicMixedSFS(16, 16)
    query = torch.zeros(1, 2, 16)
    query[0, 1, 0] = 1
    with torch.no_grad():
        layer.step_offsets.weight[:, 0] = torch.tensor([.2, .3, -.4, .5]).atanh().repeat(4)
    offsets = layer.offsets_in_key_pixels(query, torch.float32)
    assert offsets.shape == (1, 2, 8, 5, 2)
    for head in range(4):
        theta = head * math.pi / 4
        tangent = torch.tensor([math.cos(theta), math.sin(theta)])
        normal = torch.tensor([-math.sin(theta), math.cos(theta)])
        line = torch.arange(-2, 3)[:, None] * tangent
        torch.testing.assert_close(offsets[0, 0, head], line)
        bends = torch.tensor([.5, .3, 0, -.4, .1])[:, None] * normal
        torch.testing.assert_close(offsets[0, 1, head], line + bends)
        # 44bc291 generate_structured_grid, level 0 with four local heads.
        angles = [math.pi * head / 2 + math.tau * i / 5 for i in range(5)]
        expected = torch.tensor([[r * math.cos(a), r * math.sin(a)] for r, a in enumerate(angles, 1)])
        torch.testing.assert_close(offsets[0, :, 4 + head], expected.expand(2, -1, -1))
    assert not torch.count_nonzero(layer.shared_offsets_residual)
    with torch.no_grad():
        layer.shared_offsets_residual.fill_(.25)
    moved = layer.offsets_in_key_pixels(query, torch.float32)
    torch.testing.assert_close(moved[:, :, 4:], offsets[:, :, 4:] + .25)
    assert torch.equal(layer.half().spiral_base, offsets[0, 0, 4:])
    assert layer.spiral_base.dtype == torch.float32


def test_router_pixel_and_head_order():
    layer = DynamicMixedSFS(16, 16)
    query = torch.randn(2, 16, 3, 5)
    pooled = torch.randn(2, 15, 16)
    assert (layer.router(query) == .5).all()
    assert torch.equal(layer._route(pooled, query), pooled)
    with torch.no_grad():
        layer.router.weight[0, 0] = 1
    gates = layer.router(query)
    torch.testing.assert_close(gates.sum(1), torch.ones_like(query[:, 0]))
    snake = query[:, 0].sigmoid().reshape(2, 15, 1)
    first, last = pooled.chunk(2, dim=-1)
    expected = torch.cat((2 * snake * first, 2 * (1 - snake) * last), dim=-1)
    torch.testing.assert_close(layer._route(pooled, query), expected)


def test_chunk_gradients_and_per_position_epoch_statistics(tmp_path):
    layer = DynamicMixedSFS(16, 32, chunk_size=7)
    with torch.no_grad():
        layer.router.weight.normal_(std=.1)
    full = deepcopy(layer)
    full.chunk_size = 1024
    trainer = SimpleNamespace(model=layer, save_dir=tmp_path, epoch=2)
    start_router_epoch(trainer)
    layer.router(torch.randn(1, 16, 3, 5))
    # Simulate a restarted epoch. Abandoned batches and hooks must be discarded.
    start_router_epoch(trainer)
    observed = []
    for batch in (2, 1):
        key = torch.randn(batch, 32, 3, 4)
        query = torch.randn(batch, 16, 6, 8) + batch
        with torch.no_grad():
            observed.append(layer.router(query).movedim(1, -1).reshape(-1, 2))
        out = layer([key, query])
        ref = full([key, query])
        torch.testing.assert_close(out, ref)
        grad = torch.randn_like(out)
        out.backward(grad)
        ref.backward(grad)
    for param, reference in zip(layer.parameters(), full.parameters(), strict=True):
        torch.testing.assert_close(param.grad, reference.grad, atol=5e-5, rtol=1e-4)
    probabilities = torch.cat(observed)
    assert trainer.router_stats.count == len(probabilities)
    assert not trainer.router_stats.totals.requires_grad
    finish_router_epoch(trainer)
    layer.router(query)
    assert trainer.router_stats.count == len(probabilities)
    with (tmp_path / "router_stats.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert row["epoch"] == "3"
    for i, name in enumerate(("snake", "spiral")):
        assert float(row[name + "_mean"]) == pytest.approx(probabilities[:, i].mean().item())
        assert float(row[name + "_std"]) == pytest.approx(probabilities[:, i].std(correction=0).item())
    entropy = -(probabilities * probabilities.log()).sum(1).mean()
    assert float(row["entropy_nats"]) == pytest.approx(entropy.item())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed_amp(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    layer = DynamicMixedSFS(16, 16, chunk_size=17).to(device)
    features = [torch.randn(2, 16, h, w, device=device) for h, w in [(3, 4), (6, 8)]]
    with torch.autocast(device):
        out = layer(features)
    assert out.shape == features[1].shape and torch.isfinite(out).all()
    out.backward(torch.randn_like(out))
    for param in (layer.router.weight, layer.shared_offsets_residual, layer.step_offsets.weight):
        assert torch.isfinite(param.grad).all() and torch.count_nonzero(param.grad)


def test_router_analysis_masks_boxes_letterbox_and_visuals(tmp_path):
    pytest.importorskip("ultralytics")
    import cv2
    from yolo_detector.scripts.analyze_mixed_router import EXPERIMENT, analyze, parse_args, restore_gates

    grid = np.zeros((16, 16, 2), dtype=np.float32)
    grid[4:12, :, 0] = np.arange(16) / 15
    grid[4:12, :, 1] = 1 - grid[4:12, :, 0]
    restored = restore_gates(grid, (32, 64), 64)
    np.testing.assert_allclose(restored.sum(2), 1, atol=1e-6)
    np.testing.assert_allclose(restored[:, 0, 0], 0)
    np.testing.assert_allclose(restored[:, -1, 0], 1)
    images, labels, masks = (tmp_path / folder for folder in ("images/val", "labels/val", "masks"))
    for directory in (images, labels, masks):
        directory.mkdir(parents=True)
    for stem in ("a", "b", "c"):
        cv2.imwrite(str(images / f"{stem}.jpg"), np.full((32, 64, 3), 120, np.uint8))
    cv2.imwrite(str(masks / "a.png"), np.full((32, 64), 3, np.uint8))
    (labels / "a.txt").write_text("0 0.5 0.5 1 1")
    (labels / "b.txt").write_text("0 .25 .5 .5 1\n0 .25 .5 .5 1\n1 .5 .5 .5 1\n")
    (masks / "c.json").write_text(json.dumps({
        "imageHeight": 32, "imageWidth": 64,
        "shapes": [{"label": "Crack", "points": [[0, 0], [3, 0], [3, 3], [0, 3]]}],
    }))
    write_data_yaml(tmp_path)
    config = load_yaml(ROOT / f"yolo_detector/configs/experiments/{EXPERIMENT}.yaml")
    wrapper = load_yolo(ROOT / config["model"])
    wrapper.model.names = dict(enumerate(CLASS_NAMES))
    wrapper.save(tmp_path / "mixed.pt")
    output = analyze(parse_args([
        "--model", str(tmp_path / "mixed.pt"), "--data", str(tmp_path / "data.yaml"), "--device", "cpu",
        "--mask-dir", str(masks), "--output-root", str(tmp_path), "--imgsz", "64",
    ]))
    settings = json.loads((output / "settings.json").read_text())
    assert settings["sources"] == {"mask_png": 1, "gt_box_approximation": 1, "labelme_polygon": 1}
    assert settings["ignored_pixels"] == 512
    with (output / "router_regions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["pixels"]) for row in rows] == [2544, 528, 512, 2048]
    assert all(float(row["entropy_nats"]) == pytest.approx(math.log(2)) for row in rows)
    with (output / "router_per_image.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 12
    for name in ("snake", "spiral"):
        for view in ("heatmap", "overlay"):
            assert cv2.imread(str(output / "00000_a" / f"{name}_{view}.png")).shape == (32, 64, 3)


def test_six_snake_two_spiral():
    layer = DynamicMixedSFS(64, 64, directions=(0, 30, 60, 90, 120, 150), snake_heads=6, chunk_size=7)
    assert layer.snake_heads == 6 and layer.spiral_heads == 2
    assert layer.offset_base.shape == (6, 5, 2)
    assert layer.spiral_base.shape == (2, 5, 2)
    query = torch.randn(2, 64, 6, 8)
    pooled = torch.randn(2, 48, 64)
    assert torch.equal(layer._route(pooled, query), pooled)
    with torch.no_grad():
        layer.router.bias[0] = 1
    gates = layer.router(query).flatten(2).transpose(1, 2)
    expected = torch.cat((pooled[..., :48] * (2 * gates[..., :1]),
                          pooled[..., 48:] * (2 * gates[..., 1:])), dim=-1)
    torch.testing.assert_close(layer._route(pooled, query), expected)
    offsets = layer.offsets_in_key_pixels(torch.zeros(2, 48, 64), torch.float32)
    assert offsets.shape == (2, 48, 8, 5, 2)
    out = layer([torch.randn(2, 64, 3, 4), query])
    assert out.shape == query.shape
    out.backward(torch.randn_like(out))
    for param in (layer.router.weight, layer.step_offsets.weight, layer.shared_offsets_residual):
        assert torch.isfinite(param.grad).all() and torch.count_nonzero(param.grad)


def test_six_two_yaml():
    pytest.importorskip("ultralytics")
    config = load_yaml(ROOT / "yolo_detector/configs/experiments/p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual.yaml")
    model = load_yolo(ROOT / config["model"]).model
    layer = model.model[23]
    assert layer.snake_sfs.snake_heads == 6
    assert layer.snake_sfs.spiral_heads == 2
    assert tuple(int(s) for s in model.stride) == (4, 8, 16, 32)
    base = torch.randn(1, 128, 8, 8)
    layer.eval()
    with torch.no_grad():
        assert torch.equal(layer([torch.randn(1, 64, 4, 4), torch.randn(1, 64, 8, 8), base]), base)
