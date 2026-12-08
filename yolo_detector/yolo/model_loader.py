"""Load project YOLO models with their YAML layers available to Ultralytics."""

from pathlib import Path


def load_yolo(model_path: str | Path):
    from ultralytics import YOLO

    if Path(model_path).suffix.lower() in {".yaml", ".yml"}:
        from ultralytics.nn import tasks

        from yolo_detector.yolo.lfp import LFP

        tasks.LFP = LFP  # The native parser treats LFP as a channel-preserving layer.
    return YOLO(str(model_path))
