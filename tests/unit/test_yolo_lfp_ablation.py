import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from yolo_detector.scripts import ablate_lfp
from yolo_detector.yolo.lfp import LFP, haar_dwt, haar_idwt


def toy_model():
    model = SimpleNamespace(model=[None] * 15)
    for index, (_scale, source) in ablate_lfp.LATERALS.items():
        layer = LFP(gate=0.25 + 0.05 * (index - 11)).eval()
        layer.f = source
        with torch.no_grad():
            layer.attention.conv.weight.zero_()
            layer.gaussian.sigma.fill_(1.2 + 0.1 * (index - 11))
        model.model[index] = layer
    return model


@pytest.mark.parametrize("group", ablate_lfp.GROUPS)
def test_each_ablation_and_cleanup(group):
    layers = ablate_lfp.find_lfp_layers(toy_model())
    x = torch.linspace(-1.0, 1.0, 70).reshape(1, 2, 5, 7)
    ll, raw = haar_dwt(x)
    expected_bypass = {"bypass_p2": (11,), "bypass_p5": (14,), "bypass_all": (11, 12, 13, 14)}
    with torch.inference_mode():
        original = {index: layer(x) for index, layer in layers.items()}
        gates = {index: layer.gate for index, layer in layers.items()}
        sigmas = {index: layer.gaussian.sigma.clone() for index, layer in layers.items()}
        no_attention = {
            index: haar_idwt(ll, torch.where(raw.abs() < layer.gate, layer.gaussian(raw), raw), x.shape[-2:])
            for index, layer in layers.items()
        }
        with ablate_lfp.apply_ablation(layers, group):
            for index, layer in layers.items():
                assert layer.gate == (0 if group == "no_gaussian" else gates[index])
                assert torch.equal(layer.gaussian.sigma, sigmas[index])
                attention = layer.attention(ll)
                assert attention.shape == (1, 1, 3, 4) and attention.dtype == x.dtype and attention.device == x.device
                expected_attention = 1.0 if group == "no_attention" else 0.5
                torch.testing.assert_close(attention, torch.full_like(attention, expected_attention))

                output = layer(x)
                if index in expected_bypass.get(group, ()):
                    assert output is x
                elif group == "no_attention":
                    torch.testing.assert_close(output, no_attention[index])
                elif group == "no_gaussian":
                    torch.testing.assert_close(output, haar_idwt(ll, raw * 0.5, x.shape[-2:]))
                else:
                    assert output is not x
                    torch.testing.assert_close(output, original[index])
        for index, layer in layers.items():
            assert layer.gate == gates[index]
            torch.testing.assert_close(layer(x), original[index])


@pytest.mark.parametrize("group", ["no_gaussian", "no_attention", "bypass_all"])
def test_cleanup_when_evaluation_raises(group):
    layers = ablate_lfp.find_lfp_layers(toy_model())
    with pytest.raises(RuntimeError, match="evaluation failed"):
        with ablate_lfp.apply_ablation(layers, group):
            raise RuntimeError("evaluation failed")
    for index, layer in layers.items():
        assert layer.gate == 0.25 + 0.05 * (index - 11)
        assert not layer._forward_hooks
        assert not layer.attention._forward_hooks


def test_wrong_p5_source_is_rejected():
    model = toy_model()
    model.model[14].f = 2
    with pytest.raises(ValueError, match="L14 must be a P5 LFP fed by L10"):
        ablate_lfp.find_lfp_layers(model)


def fake_metrics(offset=0.0):
    return SimpleNamespace(
        names={0: "Crack", 1: "Spalling", 2: "Water stain"},
        ap_class_index=np.array([2, 0]),
        mean_results=lambda: [0.5 + offset, 0.6, 0.7, 0.8],
        class_result=lambda row: [(0.1, 0.2, 0.3, 0.4), (0.6, 0.7, 0.8, 0.9)][row],
        results_dict={"metrics/precision(B)": 0.5 + offset},
        nt_per_class=np.array([10, 0, 5]),
        confusion_matrix=SimpleNamespace(matrix=np.eye(4)),
    )


def test_class_ids_and_percentage_point_deltas():
    groups = {
        "original": {"metrics": ablate_lfp.collect_metrics(fake_metrics())},
        "no_attention": {"metrics": ablate_lfp.collect_metrics(fake_metrics(0.025))},
    }
    ablate_lfp.calculate_deltas(groups)
    assert groups["original"]["metrics"]["Crack"]["map50"] == 0.8
    assert groups["original"]["metrics"]["Water stain"]["map50"] == 0.3
    assert groups["no_attention"]["delta_pp"]["overall"]["precision"] == pytest.approx(2.5)
    assert groups["no_attention"]["delta_pp"]["Spalling"]["map50"] is None


def test_default_sweep_and_single_group_with_saved_control(tmp_path, monkeypatch, capsys):
    model = tmp_path / "best.pt"
    model.write_bytes(b"test fixture")
    data = tmp_path / "data.yaml"
    data.write_text("val: images/val\n", encoding="utf-8")
    output = tmp_path / "ablation"
    calls = []

    class FakeEvaluator:
        def __init__(self, config_path, model_path):
            assert config_path == ablate_lfp.PREDICT_CONFIG
            assert model_path == str(model)
            self.model = SimpleNamespace(model=toy_model())

        def evaluate(self, **kwargs):
            calls.append((kwargs, self.model))
            assert kwargs["data"] == str(data) and kwargs["split"] == "val"
            assert kwargs["imgsz"] == 960 and kwargs["batch"] == 16 and kwargs["device"] == "cuda:0"
            assert kwargs["exist_ok"] is False
            return fake_metrics()

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(__version__="test"))
    monkeypatch.setattr(ablate_lfp, "YOLOEvaluator", FakeEvaluator)
    monkeypatch.setattr(ablate_lfp, "OUTPUT_ROOT", output)
    argv = ["ablate_lfp.py", "--model", str(model), "--data", str(data)]
    monkeypatch.setattr(sys, "argv", argv)
    ablate_lfp.main()
    assert [args["name"] for args, _ in calls] == list(ablate_lfp.GROUPS)
    assert len({id(yolo) for _, yolo in calls}) == 6
    (run,) = output.iterdir()
    assert (run / "comparison.png").is_file()
    for group in ablate_lfp.GROUPS:
        assert (run / group / "eval_results.json").is_file()
    with (run / "summary.csv").open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 24
    assert "Per-class mAP50" in capsys.readouterr().out

    summary = run / "summary.json"
    monkeypatch.setattr(sys, "argv", [*argv, "--group", "bypass_p2", "--baseline-summary", str(summary)])
    ablate_lfp.main()
    assert [args["name"] for args, _ in calls[6:]] == ["bypass_p2"]
    (second,) = set(output.iterdir()) - {run}
    result = json.loads((second / "summary.json").read_text(encoding="utf-8"))
    assert list(result["groups"]) == ["original", "bypass_p2"]
    assert result["groups"]["original"]["eval_results"] == str(run / "original" / "eval_results.json")
