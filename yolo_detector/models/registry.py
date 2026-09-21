"""Register project-local model modules with the installed Ultralytics parser."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def register_custom_modules() -> None:
    """Teach Ultralytics' YAML parser how to construct project-local ASFF layers."""
    from ultralytics.nn import tasks
    from yolo_detector.models.modules.asff import ASFFBypassDetect, ASFFDetect

    if getattr(tasks.parse_model, "_tunnel_inspection_custom", False):
        return

    original_parse_model = tasks.parse_model
    original_detect = tasks.Detect

    def parse_model_with_asff(
        d: dict[str, Any],
        ch: int,
        verbose: bool = True,
    ):
        parsed_config = deepcopy(d)
        custom_detect = None
        custom_detect_modules = {
            "ASFFDetect": ASFFDetect,
            "ASFFBypassDetect": ASFFBypassDetect,
        }
        for layer in parsed_config.get("backbone", []) + parsed_config.get("head", []):
            if layer[2] in custom_detect_modules:
                module = custom_detect_modules[layer[2]]
                if custom_detect is not None and custom_detect is not module:
                    raise ValueError("A model cannot mix different custom Detect modules")
                layer[2] = "Detect"
                custom_detect = module

        if custom_detect is None:
            return original_parse_model(parsed_config, ch, verbose)

        # Reuse Detect's native parser branch so nc, reg_max, end2end, and the
        # scaled input channel list are forwarded without copying parse_model.
        tasks.Detect = custom_detect
        try:
            return original_parse_model(parsed_config, ch, verbose)
        finally:
            tasks.Detect = original_detect

    parse_model_with_asff._tunnel_inspection_custom = True  # type: ignore[attr-defined]
    tasks.ASFFDetect = ASFFDetect
    tasks.ASFFBypassDetect = ASFFBypassDetect
    tasks.parse_model = parse_model_with_asff
