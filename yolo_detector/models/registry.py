"""Register project-local model modules with the installed Ultralytics parser."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def register_custom_modules() -> None:
    """Teach Ultralytics' YAML parser how to construct project-local ASFF layers."""
    from ultralytics.nn import tasks
    from yolo_detector.models.modules.asff import ASFFDetect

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
        has_asff_detect = False
        for layer in parsed_config.get("backbone", []) + parsed_config.get("head", []):
            if layer[2] == "ASFFDetect":
                layer[2] = "Detect"
                has_asff_detect = True

        if not has_asff_detect:
            return original_parse_model(parsed_config, ch, verbose)

        # Reuse Detect's native parser branch so nc, reg_max, end2end, and the
        # scaled P3/P4/P5 channel list are forwarded without copying parse_model.
        tasks.Detect = ASFFDetect
        try:
            return original_parse_model(parsed_config, ch, verbose)
        finally:
            tasks.Detect = original_detect

    parse_model_with_asff._tunnel_inspection_custom = True  # type: ignore[attr-defined]
    tasks.ASFFDetect = ASFFDetect
    tasks.parse_model = parse_model_with_asff
