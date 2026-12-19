from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.scripts import final_experiments as final
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.router_ablation import intervention, MODES
from yolo_detector.yolo.yolo.sfs import BranchAwareSpatialRouter, DynamicMixedSFS


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_branch_router_amp_and_gradient(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    router = BranchAwareSpatialRouter().to(device)
    assert sum(p.numel() for p in router.parameters()) == 5762
    inputs = [torch.randn(2, c, 9, 13, device=device, requires_grad=True) for c in (48, 16)]
    with torch.autocast(device):
        gates = router(*inputs)
    assert gates.shape == (2, 2, 9, 13) and gates.dtype == torch.float32
    assert (gates == .5).all()
    gates[:, 0].mean().backward()
    assert router.logits.weight.grad.abs().sum() > 0
    with torch.no_grad():
        router.logits.weight.normal_(std=.1)
    with torch.autocast(device):
        gates = router(*inputs)
    torch.testing.assert_close(gates.sum(1), torch.ones_like(gates[:, 0]))
    gates[:, 0].mean().backward()
    for x in (*inputs, router.local[0].weight):
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_chunk_seams_and_router_inputs():
    layer = DynamicMixedSFS(64, 64, snake_heads=6, branch_aware=True, chunk_size=11)
    with torch.no_grad():
        layer.router.logits.weight.normal_(std=.1)
    full = deepcopy(layer)
    full.chunk_size = 1000
    x = [torch.randn(1, 64, 4, 6), torch.randn(1, 64, 8, 12)]
    chunks, captured = [], []
    sample = layer._sample_chunk

    def observe(*args):
        result = sample(*args)
        chunks.append(result)
        return result

    layer._sample_chunk = observe
    with layer.router.register_forward_hook(lambda m, args, gates: captured.append((args, gates))):
        out = layer(x)
    assert len(chunks) == 9 and len(captured) == 1
    (snake, spiral), gates = captured[0]
    pooled = torch.cat(chunks, dim=1).transpose(1, 2).reshape(1, 64, 8, 12)
    torch.testing.assert_close(snake, pooled[:, :48])
    torch.testing.assert_close(spiral, pooled[:, 48:])
    assert snake.requires_grad and spiral.requires_grad
    torch.testing.assert_close(out, full(x))
    out.backward(torch.randn_like(out))
    for p in (layer.step_offsets.weight, layer.shared_offsets_residual, layer.router.snake[0].weight,
              layer.router.spiral[0].weight, layer.router.logits.weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_r2_checkpoint_and_post_softmax_modes(tmp_path):
    cfg, ref = final.config(final.R2), final.config(final.FINAL)
    assert {k:cfg[k] for k in ("train", "weight_mapping", "data")} == {
        k:ref[k] for k in ("train", "weight_mapping", "data")}
    expected = final.sweep.load_yaml(ref["model"])
    expected["head"][12][3].append(True)
    assert final.sweep.load_yaml(cfg["model"]) == expected
    wrapper = load_yolo(cfg["model"])
    layer = wrapper.model.model[23]
    assert layer.alpha.item() == 0
    base = torch.randn(1, 128, 12, 16)
    result = layer([torch.randn(1, 64, 6, 8), torch.randn(1, 64, 12, 16), base])
    assert torch.equal(base, result)
    result.backward(torch.randn_like(result))
    assert torch.isfinite(layer.alpha.grad) and layer.alpha.grad != 0
    with torch.no_grad():
        layer.alpha.fill_(.25)
        layer.snake_sfs.router.logits.weight.normal_()
    run = tmp_path / final.R2 / "weights"
    run.mkdir(parents=True)
    wrapper.save(run / "best.pt")
    info = final.checkpoint(SimpleNamespace(runs=tmp_path), final.R2, 0)
    wrapper = load_yolo(info["path"])
    layer = wrapper.model.model[23]
    sampling = layer.snake_sfs
    pooled = torch.ones(1, 63, 64)
    query = torch.randn(1, 64, 7, 9)
    for mode in MODES:
        with intervention(wrapper, mode, (.25, .75), 0):
            wrapper.callbacks["on_val_batch_start"][-1](None)
            routed = sampling._route(pooled, query)
            if mode == "no_residual":
                assert layer.alpha.item() == 0
            if mode in ("snake_only", "spiral_only", "fixed_equal", "fixed_mean"):
                scale = {"snake_only": 2, "spiral_only": 0, "fixed_equal": 1, "fixed_mean": .5}[mode]
                assert (routed[..., :48] == scale).all() and (routed[..., 48:] == 2-scale).all()
        assert layer.alpha.item() == .25 and not sampling.router._forward_hooks
