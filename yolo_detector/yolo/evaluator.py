"""YOLO evaluation wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yolo_detector.yolo.trainer import load_yaml


class YOLOEvaluator:
    def __init__(self, config_path: str | Path = "yolo_detector/configs/yolo.yaml") -> None:
        from ultralytics import YOLO

        self.config = load_yaml(config_path)
        self.model = YOLO(str(self.config["model"]))

    def evaluate(self, **overrides: Any):
        predict_cfg = dict(self.config.get("predict", {}))
        predict_cfg.update(overrides)
        return self.model.val(data=str(self.config["data"]), **predict_cfg)
