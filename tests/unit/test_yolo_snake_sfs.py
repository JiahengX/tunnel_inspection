from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.trainer import ROOT, load_yaml
from yolo_detector.yolo.yolo.sfs import ResidualSnakeSFS, SnakeSFS, query_centers, sample_points


RESIDUAL_CONFIG = ROOT / "yolo_detector/configs/experiments/p2_mapped_snake_sfs_p2_only_residual.yaml"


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
    wrapper = load_yolo(path)
    model = wrapper.model
    layers = [layer for layer in model.model if isinstance(layer, SnakeSFS)]
    assert [layer.f for layer in layers] == ([[13, 12], [15, 11]] if variant else [[10, 6], [12, 4]])
    assert model.model[-1].f == ([17, 20, 23] if variant else [14, 17, 20])
    assert model.model[-3].f == [-1, 13 if variant else 10]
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


def test_snake_parser_scales_both_inputs():
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel

    path = ROOT / "yolo_detector/configs/models/yolo26_snake_sfs.yaml"
    load_yolo(path)
    config = load_yaml(path)
    config["scale"] = "s"
    layer = DetectionModel(config, verbose=False).model[11]
    assert (layer.query_conv[0].in_channels, layer.key_projection.in_channels) == (256, 512)
    weights = layer.point_weights(torch.zeros(1, 1, 256), torch.float32)
    torch.testing.assert_close(weights, torch.full((1, 1, 8, 5), 0.2))


def test_p2_mapped_snake_sfs_keeps_control_settings_and_pan():
    configs = ROOT / "yolo_detector/configs"
    control = load_yaml(configs / "experiments/p2_mapped.yaml")
    snake = load_yaml(configs / "experiments/p2_mapped_snake_sfs.yaml")
    for key in ("train", "data", "project", "exist_ok"):
        assert snake[key] == control[key]
    assert snake["name"] == "p2_mapped_snake_sfs" and snake["exist_ok"] is False
    mapping = snake["weight_mapping"]
    assert mapping["source_sha256"] == control["weight_mapping"]["source_sha256"]
    assert mapping["layers"] == {
        **{i: i for i in range(11)}, 13: 12, 16: 14, 17: 20, 19: 22, 20: 23, 22: 25,
    }
    assert mapping["detect"] == {**control["weight_mapping"]["detect"], "target_layer": 26}

    plain_model = load_yaml(ROOT / control["model"])
    snake_model = load_yaml(ROOT / snake["model"])
    assert snake_model["backbone"] == plain_model["backbone"]
    original, updated = plain_model["head"], snake_model["head"]
    fusion_channels = ((512, 1024), (512, 512), (256, 256))
    for index, channels in enumerate(fusion_channels):
        assert original[index * 3 + 2][1:] == updated[index * 2 + 1][1:]
        assert updated[index * 2][2:] == ["SnakeSFS", [
            *channels, 8, 5, [0, 45, 90, 135], 1.0, 1.0, 1024,
        ]]
    renumber = {13: 12, 16: 14, **{index: index - 3 for index in range(19, 30)}}
    for old, new in zip(original[9:], updated[6:], strict=True):
        source = [renumber.get(value, value) for value in old[0]] if isinstance(old[0], list) else old[0]
        assert new == [source, *old[1:]]


def test_p3_to_p2_zero_offsets_map_query_centers_to_key_pixels():
    layer = SnakeSFS(1, 1, n_heads=1, n_points=5)
    key = (torch.arange(3.)[:, None] * 10 + torch.arange(5.)).reshape(1, 1, 1, 3, 5)
    query = torch.zeros(1, 1, 1)
    center = query_centers(6, 10, device=key.device, dtype=key.dtype)[23:24]
    weights = torch.tensor([[[[0., 0., 1., 0., 0.]]]])
    actual = layer._sample_chunk(key, center, query, weights)
    torch.testing.assert_close(actual, torch.tensor([[[8.75]]]))


def test_residual_preserves_p2_mapped_graph_and_initialization_rules():
    base = load_yaml(RESIDUAL_CONFIG.with_name("p2_mapped.yaml"))
    direct = load_yaml(RESIDUAL_CONFIG.with_name("p2_mapped_snake_sfs_p2_only.yaml"))
    config = load_yaml(RESIDUAL_CONFIG)
    for key in ("schema_version", "train", "data", "project", "exist_ok"):
        assert config[key] == base[key]
    assert config["name"] == RESIDUAL_CONFIG.stem and not config["exist_ok"]
    mapping = base["weight_mapping"]
    assert config["weight_mapping"] == {
        **mapping,
        "layers": {src: dst + 1 if dst >= 19 else dst for src, dst in mapping["layers"].items()},
        "detect": {**mapping["detect"], "target_layer": 30},
    }
    expected = load_yaml(ROOT / base["model"])
    args = load_yaml(ROOT / direct["model"])["head"][6][3]
    expected["head"].insert(8, [[16, 2, 18], 1, "ResidualSnakeSFS", args])
    expected["head"][-1][0] = [20, 23, 26, 29]
    assert load_yaml(ROOT / config["model"]) == expected


def test_residual_full_resolution_matches_shared_p2_mapped_weights():
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel

    base = load_yolo(ROOT / load_yaml(RESIDUAL_CONFIG.with_name("p2_mapped.yaml"))["model"]).model.eval()
    path = ROOT / load_yaml(RESIDUAL_CONFIG)["model"]
    model = load_yolo(path).model.eval()
    layers = model.model
    for index, original in enumerate(base.model):
        target = layers[index if index < 19 else index + 1]
        target.load_state_dict(original.state_dict(), strict=True)
    fusion = layers[19]
    assert isinstance(fusion, ResidualSnakeSFS) and fusion.f == [16, 2, 18]
    assert fusion.alpha.shape == () and fusion.alpha.requires_grad and fusion.alpha.item() == 0
    assert fusion.proj.kernel_size == (1, 1) and fusion.proj.bias is None
    assert torch.count_nonzero(fusion.proj.weight)
    assert model.stride.tolist() == [4, 8, 16, 32]
    assert layers[30].f == [20, 23, 26, 29]
    seen = {}

    def record_shape(name):
        def capture(module, inputs, output):
            seen[name] = tuple(output.shape[1:])
            if module is fusion:
                assert torch.equal(output, inputs[0][2])
        return capture

    observed = {i: layers[i] for i in (2, 16, 18, 19, 20, 23, 26, 29)}
    observed.update(snake=fusion.snake_sfs, projection=fusion.proj)
    hooks = [module.register_forward_hook(record_shape(name)) for name, module in observed.items()]
    image = torch.rand(1, 3, 960, 960)
    with torch.inference_mode():
        expected, base_raw = base(image)
        predictions, raw = model(image)
    for hook in hooks:
        hook.remove()
    assert seen == {
        2: (64, 240, 240), 16: (64, 120, 120), 18: (128, 240, 240), 19: (128, 240, 240),
        "snake": (64, 240, 240), "projection": (128, 240, 240),
        20: (32, 240, 240), 23: (64, 120, 120), 26: (128, 60, 60), 29: (256, 30, 30),
    }
    assert torch.equal(predictions, expected) and torch.isfinite(predictions).all()
    for branch in ("one2many", "one2one"):
        for field, channels in (("boxes", 4), ("scores", 3)):
            assert raw[branch][field].shape == (1, channels, 76500)
            assert torch.equal(raw[branch][field], base_raw[branch][field])

    scaled = DetectionModel({**load_yaml(path), "scale": "s"}, verbose=False).model[19]
    assert (scaled.proj.in_channels, scaled.proj.out_channels) == (128, 256)


@pytest.mark.parametrize("device,dtype", [("cpu", torch.bfloat16), ("cuda", torch.float16)])
def test_residual_signed_alpha_with_autocast(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    layer = ResidualSnakeSFS(16, 24).to(device).eval()
    p3 = torch.randn(1, 24, 4, 5, device=device, dtype=dtype)
    p2 = torch.randn(1, 16, 8, 10, device=device, dtype=dtype)
    base = torch.cat((torch.nn.functional.interpolate(p3, scale_factor=2), p2), dim=1)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype):
        layer.alpha.fill_(-0.5)
        expected = base - 0.5 * layer.proj(layer.snake_sfs([p3, p2]))
        actual = layer([p3, p2, base])
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected)


def test_residual_two_backward_passes_and_eval_checkpoint(tmp_path):
    pytest.importorskip("ultralytics")
    from yolo_detector.yolo.evaluator import YOLOEvaluator

    wrapper = load_yolo(ROOT / load_yaml(RESIDUAL_CONFIG)["model"])
    model = wrapper.model.train()
    fusion = model.model[19]
    image = torch.rand(2, 3, 160, 160)  # 40×40 P2 queries exercise checkpointed chunks.

    def backward():
        raw = model(image)["one2many"]
        (raw["scores"].square().mean() + raw["boxes"].square().mean()).backward()

    backward()
    assert torch.isfinite(fusion.alpha.grad) and fusion.alpha.grad != 0
    for name, parameter in fusion.named_parameters():
        if name != "alpha":
            assert parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0

    with torch.no_grad():
        fusion.alpha.add_(-0.125 * fusion.alpha.grad.sign())
    model.zero_grad(set_to_none=True)
    backward()
    for layer in (fusion.proj, fusion.snake_sfs.step_offsets, fusion.snake_sfs.query_conv[0],
                  fusion.snake_sfs.key_conv[0], fusion.snake_sfs.attention_weights):
        grad = layer.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)

    checkpoint = tmp_path / "residual.pt"
    wrapper.save(checkpoint)
    restored = YOLOEvaluator(model_path=checkpoint).model.model.eval()
    loaded = restored.model[19]
    assert torch.equal(loaded.alpha, fusion.alpha)
    assert torch.equal(loaded.proj.weight, fusion.proj.weight.half().float())
    with torch.inference_mode():
        prediction, _ = restored(image)
    assert torch.isfinite(prediction).all()


def test_p2_only_replaces_one_fusion_and_keeps_control_settings():
    experiments = ROOT / "yolo_detector/configs/experiments"
    control = load_yaml(experiments / "p2_mapped.yaml")
    all_snake = load_yaml(experiments / "p2_mapped_snake_sfs.yaml")
    name = "p2_mapped_snake_sfs_p2_only"
    p2_only = load_yaml(experiments / f"{name}.yaml")
    assert p2_only["name"] == p2_only["experiment"] == name
    for key in ("schema_version", "train", "data", "project", "exist_ok"):
        assert p2_only[key] == control[key]

    base_model = load_yaml(ROOT / control["model"])
    model = load_yaml(ROOT / p2_only["model"])
    head = model.pop("head")
    base_head = base_model.pop("head")
    assert model == base_model
    assert head[:6] == base_head[:6]
    assert head[6] == [[16, 2], *load_yaml(ROOT / all_snake["model"])["head"][4][1:]]
    for old, new in zip(base_head[8:], head[7:], strict=True):
        source = [index - 1 if index >= 19 else index for index in old[0]] if isinstance(old[0], list) else old[0]
        assert new == [source, *old[1:]]

    mapping = p2_only["weight_mapping"]
    control_mapping = control["weight_mapping"]
    assert mapping["source_sha256"] == control_mapping["source_sha256"]
    assert mapping["layers"] == {
        source: target - 1 if target >= 19 else target for source, target in control_mapping["layers"].items()
    }
    assert mapping["detect"] == {**control_mapping["detect"], "target_layer": 28}


@pytest.mark.parametrize("p2_only", [False, True], ids=["all-fusions", "p2-only"])
def test_p2_snake_sfs_full_resolution_and_gradients(p2_only):
    pytest.importorskip("ultralytics")
    filename = "yolo26_p2_snake_sfs_p2_only.yaml" if p2_only else "yolo26_p2_snake_sfs.yaml"
    path = ROOT / "yolo_detector/configs/models" / filename
    model = load_yolo(path).model.eval()
    snake_layers = [layer for layer in model.model if isinstance(layer, SnakeSFS)]
    assert [(layer.i, layer.f) for layer in snake_layers] == (
        [(17, [16, 2])] if p2_only else [(11, [10, 6]), (13, [12, 4]), (15, [14, 2])]
    )
    assert model.stride.tolist() == [4, 8, 16, 32]
    detect = model.model[-1]
    assert detect.f == ([18, 21, 24, 27] if p2_only else [16, 19, 22, 25])
    for family in (detect.cv3, detect.one2one_cv3):
        assert [branch[0][1].conv.out_channels for branch in family] == [32] * 4
    fusions, detect_shapes = [], []
    hooks = [
        layer.register_forward_hook(
            lambda _, args, output: fusions.append([tuple(x.shape[1:]) for x in (*args[0], output)])
        )
        for layer in snake_layers
    ]
    hooks.append(detect.register_forward_pre_hook(
        lambda _, args: detect_shapes.extend(tuple(x.shape[1:]) for x in args[0])
    ))
    with torch.inference_mode():
        predictions, _ = model(torch.rand(1, 3, 960, 960))
    for hook in hooks:
        hook.remove()
    assert torch.isfinite(predictions).all()
    expected_fusions = [
        [(256, 30, 30), (128, 60, 60), (128, 60, 60)],
        [(128, 60, 60), (128, 120, 120), (128, 120, 120)],
        [(64, 120, 120), (64, 240, 240), (64, 240, 240)],
    ]
    assert fusions == (expected_fusions[-1:] if p2_only else expected_fusions)
    assert detect_shapes == [(32, 240, 240), (64, 120, 120), (128, 60, 60), (256, 30, 30)]

    model.train()
    outputs = model(torch.rand(2, 3, 128, 128))
    for branch in ("one2one", "one2many"):
        raw = outputs[branch]
        assert raw["boxes"].shape == (2, 4, 1360) and raw["scores"].shape == (2, 3, 1360)
    raw = outputs["one2many"]
    (raw["boxes"].square().mean() + raw["scores"].square().mean()).backward()
    for layer in snake_layers:
        for parameter in (layer.step_offsets.weight, layer.query_conv[0].weight, layer.key_conv[0].weight):
            grad = parameter.grad
            assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)


@pytest.mark.parametrize("sampling,layer_type", [
    ("snake", "ResidualSnakeSFS"), ("dynamic_mixed", "ResidualDynamicMixedSFS"),
])
def test_four_scale_lfp_residual_equivalence_gradients_and_reload(tmp_path, sampling, layer_type):
    pytest.importorskip("ultralytics")
    from yolo_detector.yolo.evaluator import YOLOEvaluator
    from yolo_detector.yolo.lfp import LFP

    control = load_yaml(RESIDUAL_CONFIG.with_name("p2_mapped_lfp.yaml"))
    config = load_yaml(RESIDUAL_CONFIG.with_name(f"p2_mapped_lfp_{sampling}_sfs_p2_only_residual.yaml"))
    assert config["train"] == {**control["train"], "deterministic": True, "amp": True, "optimizer": "auto"}
    assert config["data"] == control["data"] and not config["exist_ok"]
    mapping = control["weight_mapping"]
    assert config["weight_mapping"] == {
        **mapping,
        "layers": {src: dst + 1 if dst >= 23 else dst for src, dst in mapping["layers"].items()},
        "detect": {**mapping["detect"], "target_layer": 34},
    }
    expected = load_yaml(ROOT / control["model"])
    args = load_yaml(ROOT / load_yaml(RESIDUAL_CONFIG)["model"])["head"][8][3]
    expected["head"].insert(12, [[20, 11, 22], 1, layer_type, args])
    expected["head"][-1][0] = [24, 27, 30, 33]
    assert load_yaml(ROOT / config["model"]) == expected

    reference = load_yolo(ROOT / control["model"]).model.eval()
    wrapper = load_yolo(ROOT / config["model"])
    model = wrapper.model.eval()
    layers = model.model
    for index, original in enumerate(reference.model):
        layers[index if index < 23 else index + 1].load_state_dict(original.state_dict())
    laterals = [layer for layer in layers if isinstance(layer, LFP)]
    assert [layer.f for layer in laterals] == [2, 4, 6, 10]
    assert len({id(p) for layer in laterals for p in layer.parameters()}) == 8
    fusion = layers[23]
    assert type(fusion).__name__ == layer_type
    assert isinstance(fusion, ResidualSnakeSFS) and fusion.alpha.item() == 0
    assert layers[32].f == [-1, 14] and layers[34].f == [24, 27, 30, 33]
    assert model.stride.tolist() == [4, 8, 16, 32]

    features = {}

    def capture(layer, inputs, output):
        features[layer.i] = output

    def check_sampling_inputs(layer, inputs):
        key, query = inputs[0]
        assert key is features[20] and query is features[11]

    hooks = [layers[i].register_forward_hook(capture) for i in (11, 20, 22, 23)]
    hooks.append(fusion.snake_sfs.register_forward_pre_hook(check_sampling_inputs))
    image = torch.rand(1, 3, 960, 960)
    with torch.inference_mode():
        prediction, raw = model(image)
        original, original_raw = reference(image)
    for hook in hooks:
        hook.remove()
    assert torch.equal(features[22], features[23])
    assert torch.isfinite(prediction).all() and torch.equal(prediction, original)
    for branch in ("one2many", "one2one"):
        for field, channels in (("boxes", 4), ("scores", 3)):
            values = raw[branch][field]
            assert values.shape == (1, channels, 76500) and torch.isfinite(values).all()
            assert torch.equal(values, original_raw[branch][field])
    del features, reference, raw, original_raw

    model.train()
    for alpha in (0.0, -0.125):
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            fusion.alpha.fill_(alpha)
        output = model(image)["one2many"]
        loss = output["boxes"].square().mean() + output["scores"].square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(fusion.alpha.grad) and fusion.alpha.grad != 0
        for lateral in laterals:
            for parameter in lateral.parameters():
                assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
        parameters = [fusion.proj.weight, fusion.snake_sfs.step_offsets.weight]
        if sampling == "dynamic_mixed":
            parameters.extend([fusion.snake_sfs.shared_offsets_residual, fusion.snake_sfs.router.weight])
        for parameter in parameters:
            assert torch.isfinite(parameter.grad).all()
            assert bool(torch.count_nonzero(parameter.grad)) == (alpha != 0)

    checkpoint = tmp_path / "combined.pt"
    wrapper.save(checkpoint)
    restored = YOLOEvaluator(model_path=checkpoint).model.model.eval()
    assert restored.model[23].alpha.item() == -0.125
    with torch.inference_mode():
        assert torch.isfinite(restored(image)[0]).all()
