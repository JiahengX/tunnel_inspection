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
        self.model = YOLO(str(resolve_project_path(self.config["model"])))

    def train(self, **overrides: Any):
        train_cfg = dict(self.config.get("train", {}))
        use_weighted_sampler = bool(train_cfg.pop("use_weighted_sampler", False))
        train_cfg.update(overrides)
        data_path = resolve_project_path(train_cfg.pop("data", self.config["data"]))
        project_path = resolve_project_path(self.config.get("project", "yolo_detector/outputs/runs"))
        use_weighted_sampler = bool(train_cfg.pop("use_weighted_sampler", use_weighted_sampler))
        if use_weighted_sampler:
            install_weighted_sampler_patch()
        return self.model.train(
            data=str(data_path),
            project=str(project_path),
            name=str(self.config.get("name", "yolo26_tunnel")),
            **train_cfg,
        )
