from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from yolo_detector.yolo import trainer as trainer_module


def test_default_config_uses_the_baseline_experiment() -> None:
    assert trainer_module.DEFAULT_CONFIG == "yolo_detector/configs/experiments/baseline.yaml"
    config = trainer_module.load_yaml(trainer_module.DEFAULT_CONFIG)

    assert config["model"] == "checkpoints/weights/yolo26n.pt"
    assert config["data"] == "data/derived/yolo/augmented/data.yaml"
    assert config["name"] == "baseline"
    assert config["train"] == {
        "epochs": 100,
        "batch": 16,
        "imgsz": 960,
        "device": "cuda:0",
        "workers": 12,
        "use_weighted_sampler": False,
        "weighted_sampler_reference_data": "data/derived/yolo/original",
    }


@pytest.mark.parametrize("initialize_from", ["checkpoint_model", "pretrained_argument", "scratch"])
def test_train_preserves_arguments_and_writes_reproducibility_artifacts(
    tmp_path: Path, monkeypatch, initialize_from: str
) -> None:
    weights_path = tmp_path / "yolo26n.pt"
    weights_path.write_bytes(b"test weights")
    model_path = weights_path if initialize_from == "checkpoint_model" else tmp_path / "model.yaml"
    if model_path != weights_path:
        model_path.write_text("nc: 3\n", encoding="utf-8")
    pretrained_arg = {"pretrained": str(weights_path)} if initialize_from == "pretrained_argument" else {}
    data_path = tmp_path / "dataset.yaml"
    data_path.write_text(
        "path: dataset\ntrain: images/train\nval: images/val\nnames: {0: Crack}\n",
        encoding="utf-8",
    )
    project_path = tmp_path / "runs"
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": str(model_path),
                "data": str(data_path),
                "project": str(project_path),
                "name": "baseline",
                "exist_ok": False,
                "train": {
                    "epochs": 100,
                    "batch": 32,
                    "imgsz": 1760,
                    "workers": 8,
                    "use_weighted_sampler": False,
                    **pretrained_arg,
                },
            }
        ),
        encoding="utf-8",
    )

    class FakeYOLO:
        def __init__(self, weights: str) -> None:
            self.weights = weights
            self.callbacks: dict[str, list] = {}
            self.model = SimpleNamespace(yaml={"nc": 3, "backbone": [], "head": []})
            self.trainer = None
            self.train_kwargs = None

        def add_callback(self, event: str, callback) -> None:
            self.callbacks.setdefault(event, []).append(callback)

        def train(self, **kwargs):
            self.train_kwargs = kwargs
            save_dir = project_path / "baseline"
            args = SimpleNamespace(**kwargs, seed=0)
            self.trainer = SimpleNamespace(
                save_dir=save_dir,
                args=args,
                model=self.model,
                metrics={"metrics/mAP50(B)": 0.5},
            )
            for callback in self.callbacks["on_train_start"]:
                callback(self.trainer)
            for callback in self.callbacks["on_train_end"]:
                callback(self.trainer)
            return "fake-results"

    fake_ultralytics = SimpleNamespace(YOLO=FakeYOLO, __version__="test-version")
    monkeypatch.setitem(__import__("sys").modules, "ultralytics", fake_ultralytics)
    monkeypatch.setattr(trainer_module, "_runtime_versions", lambda: {"ultralytics": "test-version"})
    monkeypatch.setattr(trainer_module, "_git_commit", lambda: "abc123")
    monkeypatch.setattr(
        trainer_module,
        "install_weighted_sampler_patch",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("weighted sampler must stay disabled")),
    )

    trainer = trainer_module.YOLOTrainer(config_path)
    result = trainer.train(batch=16)

    assert result == "fake-results"
    assert trainer.model.train_kwargs == {
        "data": str(data_path.resolve()),
        "project": str(project_path.resolve()),
        "name": "baseline",
        "exist_ok": False,
        "epochs": 100,
        "batch": 16,
        "imgsz": 1760,
        "workers": 8,
        **pretrained_arg,
    }

    run_dir = project_path / "baseline"
    resolved = yaml.safe_load((run_dir / "experiment.resolved.yaml").read_text(encoding="utf-8"))
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    assert resolved["train"]["batch"] == 16
    assert resolved["ultralytics_args"]["seed"] == 0
    assert yaml.safe_load((run_dir / "model.yaml").read_text(encoding="utf-8"))["nc"] == 3
    assert yaml.safe_load((run_dir / "dataset.yaml").read_text(encoding="utf-8"))["path"] == "dataset"
    assert metadata["git_commit"] == "abc123"
    if initialize_from == "scratch":
        assert metadata["pretrained_weights"] is None
    else:
        assert metadata["pretrained_weights"] == {
            "path": str(weights_path.resolve()),
            "sha256": trainer_module._sha256(weights_path),
        }
    assert metadata["seed"] == 0
    assert metadata["imgsz"] == 1760
    assert metadata["batch"] == 16
    assert metadata["epochs"] == 100
    assert metrics == {"metrics/mAP50(B)": 0.5}
