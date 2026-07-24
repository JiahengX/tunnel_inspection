"""YOLO training wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from yolo_detector.sampling.weighted_sampler import install_weighted_sampler_patch


ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


class YOLOTrainer:
    def __init__(self, config_path: str | Path = "yolo_detector/configs/yolo.yaml") -> None:
        from ultralytics import YOLO

        self.config = load_yaml(config_path)
        model_path = resolve_project_path(self.config["model"]).resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"YOLO weight file not found: {model_path}")
        print(f"Loading YOLO weights: {model_path}")
        print(f"YOLO weight size: {model_path.stat().st_size / 1024 / 1024:.2f} MB")
        self.model = YOLO(str(model_path))

    def train(self, **overrides: Any):
        train_cfg = dict(self.config.get("train", {}))
        use_weighted_sampler = bool(train_cfg.pop("use_weighted_sampler", False))
        weighted_sampler_reference_data = train_cfg.pop("weighted_sampler_reference_data", "yolo_detector/datasets/original")
        train_cfg.update(overrides)
        data_path = resolve_project_path(train_cfg.pop("data", self.config["data"])).resolve()
        project_path = resolve_project_path(self.config.get("project", "yolo_detector/outputs/runs")).resolve()
        project_path.mkdir(parents=True, exist_ok=True)
        use_weighted_sampler = bool(train_cfg.pop("use_weighted_sampler", use_weighted_sampler))
        weighted_sampler_reference_data = train_cfg.pop("weighted_sampler_reference_data", weighted_sampler_reference_data)
        if use_weighted_sampler:
            install_weighted_sampler_patch(reference_dataset_dir=resolve_project_path(weighted_sampler_reference_data))
        print(f"YOLO data yaml: {data_path}")
        print(f"YOLO project dir: {project_path}")
        print(f"YOLO run name: {self.config.get('name', 'yolo26_tunnel')}")
        print(f"YOLO exist_ok: {self.config.get('exist_ok', False)}")
        results = self.model.train(
            data=str(data_path),
            project=str(project_path),
            name=str(self.config.get("name", "yolo26_tunnel")),
            exist_ok=bool(self.config.get("exist_ok", False)),
            **train_cfg,
        )
        trainer = getattr(self.model, "trainer", None)
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir is not None:
            print(f"YOLO save dir: {save_dir}")
            print(f"YOLO best weight: {Path(save_dir) / 'weights' / 'best.pt'}")
            print(f"YOLO last weight: {Path(save_dir) / 'weights' / 'last.pt'}")
        return results
