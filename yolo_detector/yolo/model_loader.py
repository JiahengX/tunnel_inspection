"""Load project YOLO models with their YAML layers available to Ultralytics."""

from copy import deepcopy
from pathlib import Path
from types import FunctionType

HISTORICAL_RUN_NAMES = {
    "p2_mapped_lfp": "p2_lfp",
    "p2_mapped_lfp_3scale": "p2_lfp_3scale",
}


def resolve_run_checkpoint(path: Path) -> Path:
    """Prefer the requested checkpoint and fall back to a renamed run's historical directory."""
    if path.suffix.lower() != ".pt" or path.parent.name != "weights" or path.is_file():
        return path
    run_dir = path.parent.parent
    historical_name = HISTORICAL_RUN_NAMES.get(run_dir.name)
    if historical_name is not None:
        historical_path = run_dir.with_name(historical_name) / "weights" / path.name
        if historical_path.is_file():
            return historical_path
    return path


def _register_snake_sfs_parser(tasks) -> None:
    original = tasks.parse_model
    if getattr(original, "_supports_snake_sfs", False):
        return

    from yolo_detector.yolo.yolo.sfs import (
        DynamicMixedSFS, ResidualDualSourceSFS, ResidualDynamicMixedSFS, ResidualSnakeSFS, SnakeSFS,
        ResidualSeparateBNDualSourceSFS,
    )

    # CBFuse tracks the last input's width: Query for direct fusion, Concat for residual.
    supported = (SnakeSFS, ResidualSnakeSFS, DynamicMixedSFS, ResidualDynamicMixedSFS,
                 ResidualDualSourceSFS, ResidualSeparateBNDualSourceSFS)
    variants = {cls.__name__: cls for cls in supported}

    def parse_model(config, ch, verbose=True):
        layers = config["backbone"] + config["head"]
        used = {layer[2] for layer in layers} & variants.keys()
        if not used:
            return original(config, ch, verbose)
        if len(used) > 1 or any(layer[2] == "CBFuse" for layer in layers):
            raise ValueError("The native CBFuse slot can handle only one fusion type per model")
        variant = used.pop()
        namespace = {**original.__globals__, "CBFuse": variants[variant], variant: variants[variant]}
        parse_snake_sfs = FunctionType(original.__code__, namespace, argdefs=original.__defaults__)
        config = deepcopy(config)
        scales = config.get("scales")
        if scales:
            _, width, maximum = scales[config.get("scale") or next(iter(scales))]
        else:
            width, maximum = config.get("width_multiple", 1.0), float("inf")
        for _, _, layer, args in config["backbone"] + config["head"]:
            if layer == variant:
                args[:2] = [tasks.make_divisible(min(channels, maximum) * width, 8) for channels in args[:2]]
        return parse_snake_sfs(config, ch, verbose)

    parse_model._supports_snake_sfs = True
    tasks.parse_model = parse_model


def load_yolo(model_path: str | Path):
    from ultralytics import YOLO

    if Path(model_path).suffix.lower() in {".yaml", ".yml"}:
        from ultralytics.nn import tasks

        from yolo_detector.yolo.lfp import LFP

        tasks.LFP = LFP  # The native parser treats LFP as a channel-preserving layer.
        _register_snake_sfs_parser(tasks)
    checkpoint = Path(model_path)
    resolved = resolve_run_checkpoint(checkpoint)
    return YOLO(str(model_path) if resolved == checkpoint else str(resolved))
