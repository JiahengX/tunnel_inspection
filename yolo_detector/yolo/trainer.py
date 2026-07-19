"""YOLO training wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class YOLOTrainer:
    def __init__(self, config_path: str | Path = "yolo_detector/configs/yolo.yaml") -> None:
        from ultralytics import YOLO

        self.config = load_yaml(config_path)
        self.model = YOLO(str(self.config["model"]))

    def train(self, **overrides: Any):
        train_cfg = dict(self.config.get("train", {}))
        train_cfg.update(overrides)
        return self.model.train(
            data=str(self.config["data"]),
            project=str(self.config.get("project", "yolo_detector/outputs/runs")),
            name=str(self.config.get("name", "yolo26_tunnel")),
            **train_cfg,
        )
