from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from yolo_detector.yolo import trainer as trainer_module


def test_baseline_config_fixes_only_explicit_training_values() -> None:
    config = trainer_module.load_yaml("yolo_detector/configs/experiments/baseline.yaml")

    assert config["model"] == "yolo_detector/weights/yolo26n.pt"
    assert config["data"] == "yolo_detector/configs/datasets/tunnel_3class.yaml"
    assert config["name"] == "yolo26_tunnel"
    assert config["train"] == {
        "epochs": 100,
        "batch": 32,
        "imgsz": 1760,
        "workers": 8,
        "use_weighted_sampler": False,
    }


def test_baseline_dataset_config_matches_existing_three_class_dataset() -> None:
    baseline_data = trainer_module.load_yaml("yolo_detector/configs/datasets/tunnel_3class.yaml")
    existing_data = trainer_module.load_yaml("yolo_detector/datasets/original/data.yaml")

    assert baseline_data == existing_data


def test_train_preserves_arguments_and_writes_reproducibility_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    model_path = tmp_path / "yolo26n.pt"
    model_path.write_bytes(b"test weights")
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
    assert metadata["pretrained_weights"]["path"] == str(model_path.resolve())
    assert metadata["seed"] == 0
    assert metadata["imgsz"] == 1760
    assert metadata["batch"] == 16
    assert metadata["epochs"] == 100
    assert metrics == {"metrics/mAP50(B)": 0.5}
