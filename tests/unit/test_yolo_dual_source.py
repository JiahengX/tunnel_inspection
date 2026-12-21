from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.scripts import final_experiments as final
from yolo_detector.yolo import diagnostic_features as diagnostics
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.yolo import sfs


def models():
    return [load_yolo(final.config(name)["model"]).model.eval() for name in (final.R2, final.DUAL_R2)]


@torch.no_grad()
def test_dual_source_wiring_checkpoint_and_diagnostics(tmp_path):
    cfg = final.config(final.DUAL_R2)
    assert cfg == dict(final.config(final.R2), name=final.DUAL_R2, experiment=final.DUAL_R2,
                       model="yolo_detector/configs/models/yolo26_r2_dual_source_sampling.yaml")
    wrapper = load_yolo(cfg["model"])
    net = wrapper.model.eval()
    ref = load_yolo(final.config(final.R2)["model"]).model.eval()
    assert sum(p.numel() for p in net.parameters()) == sum(p.numel() for p in ref.parameters())
    net.load_state_dict(ref.state_dict(), strict=True)
    layer = net.model[23]
    module = layer.snake_sfs
    assert isinstance(module, sfs.DualSourceSFS)
    assert layer.f == [20, 11, 22] and layer.alpha.item() == 0.
    assert (module.snake_heads, module.spiral_heads, module.n_points) == (6, 2, 5)
    assert module.directions == (0, 30, 60, 90, 120, 150)
    assert (module.spacing, module.max_step_offset, module.snake_scale, module.spiral_scale) == (1., 1., 2., 1.)
    assert net.stride.tolist() == [4, 8, 16, 32]
    captured, keys, queries = {}, [], []
    x = torch.rand(1, 3, 96, 128)
    with ExitStack() as stack:
        for i in (11, 20, 22, 23):
            stack.enter_context(net.model[i].register_forward_hook(
                lambda m, args, out, i=i: captured.update({i: out})))
        stack.enter_context(module.key_conv.register_forward_pre_hook(lambda m, args: keys.append(args[0])))
        stack.enter_context(module.query_conv.register_forward_pre_hook(lambda m, args: queries.append(args[0])))
        result = net(x)
    assert len(queries) == 1 and queries[0] is captured[11]
    assert len(keys) == 2 and keys[0] is captured[11] and keys[1] is captured[20]
    assert torch.equal(captured[22], captured[23])
    torch.testing.assert_close(result, ref(x), atol=0, rtol=0)
    layer.alpha.fill_(.25)
    path = tmp_path / final.DUAL_R2 / "weights/best.pt"
    path.parent.mkdir(parents=True)
    wrapper.save(path)
    info = final.checkpoint(SimpleNamespace(runs=tmp_path), final.DUAL_R2, 0)
    restored = load_yolo(info["path"]).model.eval()
    assert isinstance(restored.model[23].snake_sfs, sfs.DualSourceSFS)
    assert restored.model[23].alpha.item() == .25
    frame = dict(sampling=True, mask=np.ones((96, 96), np.uint8), seed=0, index=0, queries=1)
    with diagnostics.capture(restored, [frame]) as (maps, points):
        assert torch.isfinite(restored(torch.rand(1, 3, 96, 96))[0]).all()
    assert maps["L23_snake"].shape[1] == 48 and maps["L23_spiral"].shape[1] == 16
    assert points
    for *_, center, region, zone, xy in points:
        radii = np.linalg.norm((xy - center) * 96, axis=-1)
        np.testing.assert_allclose(radii[:6], np.tile([16, 8, 0, 8, 16], (6, 1)), atol=.01)
        np.testing.assert_allclose(radii[6:], np.tile([8, 16, 24, 32, 40], (2, 1)), atol=.02)


@torch.no_grad()
def test_per_source_projected_channels_and_grids():
    original, dual = (net.model[23].snake_sfs for net in models())
    dual.step_offsets.bias.normal_(std=.25)
    dual.shared_offsets_residual.normal_(std=.2)
    dual.attention_weights.weight.normal_(std=.05)
    original.load_state_dict(dual.state_dict())
    p3, p2 = torch.randn(2, 64, 5, 7), torch.randn(2, 64, 10, 14)
    with patch.object(sfs, "sample_points", wraps=sfs.sample_points) as calls:
        dual([p3, p2])
    assert len(calls.call_args_list) == 2
    query = original.query_norm(original.query_conv(p2).flatten(2).transpose(1, 2))
    weights = original.point_weights(query, torch.float32)
    offsets = original.offsets_in_key_pixels(query, torch.float32) / torch.tensor([7., 5.])
    expected_centers = sfs.query_centers(10, 14, device=p2.device, dtype=p2.dtype)
    for call, feature, heads in zip(calls.call_args_list, (p2, p3), (slice(0, 6), slice(6, 8))):
        values, centers, delta, point_weights = call.args
        full = original._project_values(feature)
        torch.testing.assert_close(values, full[:, heads])
        torch.testing.assert_close(centers, expected_centers)
        torch.testing.assert_close(delta, offsets[:, :, heads])
        torch.testing.assert_close(point_weights, weights[:, :, heads])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dual_amp_checkpoint_recomputation(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    layer = load_yolo(final.config(final.DUAL_R2)["model"]).model.model[23].train().to(device)
    m = layer.snake_sfs
    m.chunk_size = 31
    p3, p2, base = [torch.randn(2, c, h, w, device=device, requires_grad=True)
                    for c, h, w in ((64, 5, 7), (64, 10, 14), (128, 10, 14))]
    with torch.no_grad():
        layer.alpha.fill_(.25)
    with torch.autocast(device):
        output = layer([p3, p2, base])
    assert output.shape == base.shape and torch.isfinite(output).all()
    output.backward(torch.randn_like(output))
    for param in (p2, p3, m.query_conv[0].weight, m.key_conv[0].weight, m.value_proj.weight,
                  m.step_offsets.weight, m.shared_offsets_residual, m.router.logits.weight, layer.proj.weight, layer.alpha):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


def test_per_branch_mask_hits():
    from collections import defaultdict

    from yolo_detector.yolo.diagnostic_features import sampling_rows

    model = load_yolo(final.config(final.DUAL_R2)["model"]).model.eval()
    mask = np.zeros((96, 96), np.uint8)
    # Exactly one foreground Query. Mark sample endpoints at the expected physical radii.
    mask[50, 50] = 1
    frame = dict(sampling=True, mask=mask, image=np.zeros((96, 96, 3), np.uint8),
                 valid=(0, 0, 96, 96), seed=0, index=0, queries=1)
    with torch.inference_mode(), diagnostics.capture(model, [frame]) as (maps, points):
        model(torch.rand(1, 3, 96, 96))
    mask[50, [34, 42, 58, 66]] = 1
    tables = defaultdict(list)
    sampling_rows(frame, maps, points, 0, {}, tables, None, True)
    hits = {r["head"]: r["same_region_rate"] for r in tables["sampling"] if r["region"] == "Crack"}
    assert hits[0] == 1.0
    assert hits[6] == hits[7] == .2


def test_size_precision_counts_duplicates_and_wrong_classes():
    from yolo_detector.scripts import eval_resolution as res

    im = res.sweep.ImageDetections.from_record(dict(
        classes=[0, 0, 1], scores=[.8, .7, .6], gt_classes=[0], gt_sizes=[24],
        iou=[[.7, .5, .9]]), .5)
    _, sizes = res.metrics([im], .15, ap=False)
    res.size_precision(sizes, [im], {id(im): ["medium", "small", "large"]}, .15)
    rows = {(r["class"], r["size"]): r for r in sizes}
    assert rows["Crack", "small"]["precision"] == .5
    assert rows["Spalling", "large"]["fp_count"] == 1
    assert sum(r["fp_count"] for r in sizes if r["class"] == "overall") == 2
