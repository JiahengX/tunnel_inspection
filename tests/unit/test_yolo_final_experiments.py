from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.scripts import final_experiments as final
from yolo_detector.yolo.final_metrics import report
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.router_ablation import intervention, reroute


def test_spatial_interventions():
    gates = torch.randn(3, 2, 5, 7).softmax(1)
    assert reroute(gates, "dynamic") is gates
    for mode, expected in (("fixed_equal", .5), ("fixed_mean", .3), ("snake_only", 1.), ("spiral_only", 0.)):
        result = reroute(gates, mode, [.3, .7])
        assert (result[:, 0] == expected).all()
        torch.testing.assert_close(result.sum(1), torch.ones_like(gates[:, 0]))
    result = reroute(gates, "image_mean")
    torch.testing.assert_close(result, gates.mean((2,3), keepdim=True).expand_as(gates))
    def shuffle():
        return reroute(gates, "spatial_shuffle", generator=torch.Generator().manual_seed(42))
    assert torch.equal(shuffle(), shuffle()) and not torch.equal(shuffle(), gates)
    torch.testing.assert_close(shuffle().sum(1), torch.ones_like(gates[:, 0]))
    assert torch.equal(shuffle().flatten(2).sort().values, gates.flatten(2).sort().values)


@torch.no_grad()
def test_dynamic_equivalence_and_restoration(tmp_path):
    wrapper = load_yolo(final.config(final.FINAL)["model"])
    layer = wrapper.model.model[23]
    layer.alpha.fill_(-.25)
    layer.snake_sfs.router.weight.normal_()
    path = tmp_path / "best.pt"
    wrapper.save(path)
    wrapper = load_yolo(path)
    model = wrapper.model.eval()
    image = torch.rand(1, 3, 96, 96)
    original = model(image)
    with intervention(wrapper, "dynamic", None, 0) as stats:
        wrapper.callbacks["on_val_batch_start"][-1](None)
        torch.testing.assert_close(model(image), original, atol=0, rtol=0)
        assert stats.count == 24**2
    with intervention(wrapper, "no_residual", None, 0):
        wrapper.callbacks["on_val_batch_start"][-1](None)
        assert model.model[23].alpha.item() == 0
    assert model.model[23].alpha.item() == -.25
    assert not model.model[23].snake_sfs.router._forward_hooks


def test_ap_uses_low_score_candidates(tmp_path):
    image = final.sweep.ImageDetections.from_record(
        dict(scores=[.12,.7], classes=[0,1], gt_classes=[0], gt_sizes=[16], iou=[[1.,0.]]), .5)
    rows, matrix, sizes = report([image], tmp_path)
    assert rows[0]["map50_95"] > .99 and rows[0]["recall"] == 0
    assert rows[3]["map50"] is None and rows[3]["fp"] == 1
    assert rows[3]["fn"] == 1 and matrix[1][3] == 1
    assert sizes[0]["fn_count"] == 1


def test_seed_plans_and_stats(monkeypatch, tmp_path):
    calls = []

    class Trainer:
        def __init__(self, path):
            pass

        def train(self):
            calls.append(self.config)

    monkeypatch.setattr(final, "YOLOTrainer", Trainer)
    monkeypatch.setattr(final.sweep, "resolve_path", lambda path: tmp_path)
    (tmp_path / "p2_mapped_seed1").mkdir()
    final.train_seeds(SimpleNamespace(models=["p2_mapped"], seeds=[0,1,2], execute=True))
    cfg, = calls
    assert cfg["train"] == {**final.config("p2_mapped")["train"], "seed": 2}
    assert cfg["name"] == "p2_mapped_seed2" and not cfg["exist_ok"]
    stats, = final.summarize([dict(model="x", group="macro", seed=i, recall=i/2) for i in range(3)])
    assert stats["mean"] == stats["std"] == .5


def test_historical_run_and_stringified_mapping(tmp_path):
    from yolo_detector.yolo.trainer import _write_yaml

    cfg = final.config("p2_mapped_lfp")
    run = tmp_path / "p2_lfp"
    (run / "weights").mkdir(parents=True)
    load_yolo(cfg["model"]).save(run / "weights/best.pt")
    _write_yaml(run / "experiment.resolved.yaml", cfg)
    args = SimpleNamespace(runs=tmp_path)
    assert final.checkpoint(args, "p2_mapped_lfp", 0)["path"] == str(run / "weights/best.pt")
    cfg["weight_mapping"]["detect"]["target_layer"] = 999
    _write_yaml(run / "experiment.resolved.yaml", cfg)
    with pytest.raises(ValueError, match="mapping mismatch"):
        final.checkpoint(args, "p2_mapped_lfp", 0)
