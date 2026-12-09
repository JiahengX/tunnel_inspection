"""Load project YOLO models with their YAML layers available to Ultralytics."""

from copy import deepcopy
from pathlib import Path
from types import FunctionType


def _register_sfs_parser(tasks, sfs_classes) -> None:
    original = tasks.parse_model
    if getattr(original, "_supports_sfs", False):
        return

    # Reuse the native CBFuse branch: it supports multiple inputs and tracks
    # the last input's output width (our Query). Keep the alias private.
    def parse_model(config, ch, verbose=True):
        layers = config["backbone"] + config["head"]
        variants = {layer[2] for layer in layers} & sfs_classes.keys()
        if not variants:
            return original(config, ch, verbose)
        if len(variants) != 1 or any(layer[2] == "CBFuse" for layer in layers):
            raise ValueError("An SFS model must use a single sampling variant and reserves the native CBFuse slot")
        (variant,) = variants
        namespace = {**original.__globals__, "CBFuse": sfs_classes[variant], variant: sfs_classes[variant]}
        parse_sfs = FunctionType(original.__code__, namespace, argdefs=original.__defaults__)
        config = deepcopy(config)
        scales = config.get("scales")
        if scales:
            _, width, maximum = scales[config.get("scale") or next(iter(scales))]
        else:
            width, maximum = config.get("width_multiple", 1.0), float("inf")
        for _, _, layer, args in config["backbone"] + config["head"]:
            if layer == variant:
                args[:2] = [tasks.make_divisible(min(channels, maximum) * width, 8) for channels in args[:2]]
        return parse_sfs(config, ch, verbose)

    parse_model._supports_sfs = True
    tasks.parse_model = parse_model


def load_yolo(model_path: str | Path):
    from ultralytics import YOLO

    if Path(model_path).suffix.lower() in {".yaml", ".yml"}:
        from ultralytics.nn import tasks

        from yolo_detector.yolo.lfp import LFP
        from yolo_detector.yolo.yolo.sfs import SFS, SnakeSFS

        tasks.LFP = LFP  # The native parser treats LFP as a channel-preserving layer.
        _register_sfs_parser(tasks, {"SFS": SFS, "SnakeSFS": SnakeSFS})
    return YOLO(str(model_path))
