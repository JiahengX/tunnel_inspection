"""Register project-local model modules with the installed Ultralytics parser."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def register_custom_modules() -> None:
    """Teach Ultralytics' YAML parser how to construct project-local modules."""
    from ultralytics.nn import tasks
    from yolo_detector.models.modules.aspp import ASPP
    from yolo_detector.models.modules.asff import ASFFBypassDetect, ASFFDetect

    if getattr(tasks.parse_model, "_tunnel_inspection_custom", False):
        return

    original_parse_model = tasks.parse_model
    original_detect = tasks.Detect
    original_sppf = tasks.SPPF

    def parse_model_with_custom_modules(
        d: dict[str, Any],
        ch: int,
        verbose: bool = True,
    ):
        parsed_config = deepcopy(d)
        custom_detect = None
        has_aspp = False
        custom_detect_modules = {
            "ASFFDetect": ASFFDetect,
            "ASFFBypassDetect": ASFFBypassDetect,
        }
        for layer in parsed_config.get("backbone", []) + parsed_config.get("head", []):
            if layer[2] == "ASPP":
                layer[2] = "SPPF"
                has_aspp = True
            if layer[2] in custom_detect_modules:
                module = custom_detect_modules[layer[2]]
                if custom_detect is not None and custom_detect is not module:
                    raise ValueError("A model cannot mix different custom Detect modules")
                layer[2] = "Detect"
                custom_detect = module

        if custom_detect is None and not has_aspp:
            return original_parse_model(parsed_config, ch, verbose)

        # Reuse native parser branches so width-scaled input/output channels are
        # forwarded without copying parse_model.
        if custom_detect is not None:
            tasks.Detect = custom_detect
        if has_aspp:
            tasks.SPPF = ASPP
        try:
            return original_parse_model(parsed_config, ch, verbose)
        finally:
            tasks.Detect = original_detect
            tasks.SPPF = original_sppf

    parse_model_with_custom_modules._tunnel_inspection_custom = True  # type: ignore[attr-defined]
    tasks.ASFFDetect = ASFFDetect
    tasks.ASFFBypassDetect = ASFFBypassDetect
    tasks.ASPP = ASPP
    tasks.parse_model = parse_model_with_custom_modules
