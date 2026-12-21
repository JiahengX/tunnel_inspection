import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.scripts import final_experiments as final
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.yolo.sfs import SeparateBNDualSourceSFS


def test_separate_bn_model(tmp_path):
    cfg = final.config(final.SEPARATE_BN_R2)
    old = final.config(final.DUAL_R2)
    assert cfg == dict(old, experiment=final.SEPARATE_BN_R2, name=final.SEPARATE_BN_R2,
                       model="yolo_detector/configs/models/yolo26_r2_dual_source_separate_bn.yaml")
    wrapper = load_yolo(cfg["model"])
    net = wrapper.model.eval()
    ref = load_yolo(old["model"]).model.eval()
    m = net.model[23].snake_sfs
    assert isinstance(m, SeparateBNDualSourceSFS)
    assert net.model[23].f == [20, 11, 22]
    assert net.stride.tolist() == [4, 8, 16, 32]
    assert sum(p.numel() for p in net.parameters()) - sum(p.numel() for p in ref.parameters()) == 128
    missing, unexpected = net.load_state_dict(ref.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) == {"model.23.snake_sfs.p3_key_bn." + k for k in m.p3_key_bn.state_dict()
                            if k != "num_batches_tracked"}
    m.p3_key_bn.load_state_dict(m.key_conv[1].state_dict())
    with torch.no_grad():
        net.model[23].alpha.fill_(.25)
        ref.model[23].alpha.fill_(.25)
        x = torch.rand(1, 3, 96, 128)
        torch.testing.assert_close(net(x), ref(x), atol=0, rtol=0)
    path = tmp_path / "separate.pt"
    wrapper.save(path)
    restored = load_yolo(path).model.eval().model[23].snake_sfs
    assert isinstance(restored, SeparateBNDualSourceSFS)
    assert restored.p3_key_bn is not restored.key_conv[1]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_independent_bn_and_shared_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    m = SeparateBNDualSourceSFS(64, 64, 8, 5, (0, 30, 60, 90, 120, 150),
                               1., 1., 31, 6, True, 2., 1.).to(device).train()
    p2 = torch.randn(2, 64, 10, 14, device=device, requires_grad=True)
    p3 = (torch.randn(2, 64, 5, 7, device=device) + 5).requires_grad_()
    p2_bn, p3_bn = m.key_conv[1], m.p3_key_bn
    assert p2_bn.weight.data_ptr() != p3_bn.weight.data_ptr()
    with torch.autocast(device):
        output = m([p3, p2])
    assert output.shape == p2.shape and torch.isfinite(output).all()
    assert p2_bn.num_batches_tracked.item() == p3_bn.num_batches_tracked.item() == 1
    assert not torch.equal(p2_bn.running_mean, p3_bn.running_mean)
    output.backward(torch.randn_like(output))
    for param in (p2, p3, m.key_conv[0].weight, p2_bn.weight, p3_bn.weight,
                  p2_bn.bias, p3_bn.bias, m.value_proj.weight):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0
