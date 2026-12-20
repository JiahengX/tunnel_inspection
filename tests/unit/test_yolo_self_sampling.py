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


def test_self_sampling_config_connections_and_reload(tmp_path):
    ref, cfg = final.config(final.R2), final.config(final.SELF_R2)
    assert cfg == dict(ref, name=final.SELF_R2, experiment=final.SELF_R2,
                       model="yolo_detector/configs/models/yolo26_r2_p2_self_sampling.yaml")
    yaml = final.sweep.load_yaml(ref["model"])
    yaml["head"][12][0] = [11, 11, 22]
    yaml["head"][12][3].extend([2., 2.])
    assert yaml == final.sweep.load_yaml(cfg["model"])
    wrapper = load_yolo(cfg["model"])
    net = wrapper.model.eval()
    assert net.stride.tolist() == [4, 8, 16, 32]
    assert sum(p.numel() for p in net.parameters()) == sum(
        p.numel() for p in load_yolo(ref["model"]).model.parameters())
    sampler = net.model[23].snake_sfs
    assert net.model[23].alpha.item() == 0

    captured = {}

    def save(name):
        def hook(module, inputs, output):
            captured[name] = output
        return hook

    def inspect(module, inputs):
        key, query = inputs[0]
        assert key is query is captured[11]
        assert key.shape == (1, 64, 24, 32)
        captured["checked"] = True

    with torch.no_grad(), ExitStack() as stack:
        for i in (11, 20, 22, 23):
            stack.enter_context(net.model[i].register_forward_hook(save(i)))
        stack.enter_context(sampler.register_forward_pre_hook(inspect))
        net(torch.randn(1, 3, 96, 128))
    assert captured["checked"]
    up = torch.nn.functional.interpolate(captured[20], scale_factor=2, mode="nearest")
    assert torch.equal(captured[22], torch.cat((up, captured[11]), 1))
    assert torch.equal(captured[22], captured[23])

    path = tmp_path / final.SELF_R2 / "weights/best.pt"
    path.parent.mkdir(parents=True)
    wrapper.save(path)
    info = final.checkpoint(SimpleNamespace(runs=tmp_path), final.SELF_R2, 0)
    model = load_yolo(info["path"]).model.eval()
    layer = model.model[23]
    assert layer.f == [11, 11, 22]
    assert (layer.snake_sfs.snake_scale, layer.snake_sfs.spiral_scale) == (2., 2.)
    frame = dict(sampling=True, mask=np.ones((96, 96), np.uint8), seed=0, index=0, queries=1)
    with torch.no_grad(), diagnostics.capture(model, [frame]) as (maps, points):
        assert torch.isfinite(model(torch.randn(1, 3, 96, 96))[0]).all()
    assert maps["L23_router"].shape == (1, 2, 24, 24)
    assert points
    for _, _, _, center, _, _, xy in points:
        radii = np.linalg.norm((xy - center) * 96, axis=-1)
        np.testing.assert_allclose(radii[:6], np.tile([16, 8, 0, 8, 16], (6, 1)), atol=.01)
        np.testing.assert_allclose(radii[6:], np.tile([8, 16, 24, 32, 40], (2, 1)), atol=.02)


def test_normalized_grid_and_gradients():
    original = load_yolo(final.config(final.R2)["model"]).model.model[23].snake_sfs
    residual = load_yolo(final.config(final.SELF_R2)["model"]).model.model[23]
    sampler = residual.snake_sfs
    with torch.no_grad():
        original.step_offsets.bias.normal_(std=.3)
        original.shared_offsets_residual.normal_(std=.2)
    sampler.load_state_dict(original.state_dict())
    p2 = torch.randn(2, 64, 32, 36, requires_grad=True)
    p3 = torch.randn(2, 64, 16, 18)

    def locations(module, key):
        with torch.no_grad(), patch.object(sfs, "sample_points", wraps=sfs.sample_points) as calls:
            module.eval()([key, p2])
        assert len(calls.call_args_list) == 2
        return torch.cat([centers[None, :, None, None, :] + offsets
                          for (_, centers, offsets, _), _kwargs in calls.call_args_list], dim=1)

    torch.testing.assert_close(locations(original, p3), locations(sampler, p2), rtol=0, atol=0)
    residual.train()
    base = torch.randn(2, 128, 32, 36)
    for alpha in (0., .25):
        residual.zero_grad(set_to_none=True)
        with torch.no_grad():
            residual.alpha.fill_(alpha)
        output = residual([p2, p2, base])
        output.backward(torch.randn_like(output))
        assert torch.isfinite(residual.alpha.grad) and residual.alpha.grad != 0
        for p in (p2, sampler.key_conv[0].weight, sampler.query_conv[0].weight, sampler.value_proj.weight,
                  sampler.step_offsets.weight, sampler.shared_offsets_residual, sampler.router.logits.weight):
            assert torch.isfinite(p.grad).all()
            assert bool(p.grad.abs().sum()) == bool(alpha)
