"""Convert vision detection results into compact LLM input."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


DEFAULT_CLASSES = ("Crack", "Spalling", "Water stain")


def load_detection_result(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)

    path = Path(source)
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Detection JSON must contain an object: {path}")
    return data


def format_detection_result(
    source: str | Path | Mapping[str, Any],
    class_names: Sequence[str] = DEFAULT_CLASSES,
) -> dict[str, Any]:
    result = load_detection_result(source)
    segments = result.get("segments") or []
    if not isinstance(segments, list):
        raise ValueError("Detection result field 'segments' must be a list.")

    defects: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for segment in segments:
        if not isinstance(segment, Mapping):
            continue
        class_name = str(segment.get("class_name", "Unknown"))
        counts[class_name] += 1
        box = segment.get("box_xyxy", segment.get("bbox"))
        defects.append(
            {
                "type": class_name,
                "confidence": _optional_float(segment.get("confidence")),
                "sam_quality": _optional_float(segment.get("sam_predicted_iou")),
                "bbox_xyxy": _float_list(box),
            }
        )

    defects.sort(key=lambda item: item["confidence"] or 0.0, reverse=True)
    summary = {name: counts.get(name, 0) for name in class_names}
    summary.update({name: count for name, count in counts.items() if name not in summary})

    formatted: dict[str, Any] = {
        "image_id": str(result.get("image_id", "unknown")),
        "image_shape": result.get("image_shape"),
        "summary": summary,
        "total_defects": len(defects),
        "defects": defects,
    }
    if result.get("error"):
        formatted["vision_error"] = str(result["error"])
    return formatted


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    return [float(item) for item in value]
