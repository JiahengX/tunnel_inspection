"""YOLO evaluation wrapper and bad-case visualization export."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from yolo_detector.yolo.model_loader import load_yolo

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


@dataclass(frozen=True)
class EvalBox:
    class_id: int
    xyxy: tuple[float, float, float, float]
    confidence: float | None = None


def box_iou(left: EvalBox, right: EvalBox) -> float:
    lx1, ly1, lx2, ly2 = left.xyxy
    rx1, ry1, rx2, ry2 = right.xyxy
    intersection = max(min(lx2, rx2) - max(lx1, rx1), 0.0) * max(min(ly2, ry2) - max(ly1, ry1), 0.0)
    left_area = max(lx2 - lx1, 0.0) * max(ly2 - ly1, 0.0)
    right_area = max(rx2 - rx1, 0.0) * max(ry2 - ry1, 0.0)
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def match_predictions(
    predictions: list[EvalBox],
    ground_truth: list[EvalBox],
    match_iou: float,
) -> tuple[set[int], set[int]]:
    """Return one-to-one, same-class prediction and GT matches."""
    candidates: list[tuple[float, int, int]] = []
    for prediction_index, prediction in enumerate(predictions):
        for gt_index, gt_box in enumerate(ground_truth):
            if prediction.class_id != gt_box.class_id:
                continue
            iou = box_iou(prediction, gt_box)
            if iou >= match_iou:
                candidates.append((iou, prediction_index, gt_index))

    matched_predictions: set[int] = set()
    matched_ground_truth: set[int] = set()
    for _iou, prediction_index, gt_index in sorted(candidates, reverse=True):
        if prediction_index in matched_predictions or gt_index in matched_ground_truth:
            continue
        matched_predictions.add(prediction_index)
        matched_ground_truth.add(gt_index)
    return matched_predictions, matched_ground_truth


def _dataset_split(data_path: Path, split: str) -> tuple[list[Path], dict[int, str]]:
    data = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    if split not in data:
        raise KeyError(f"Dataset YAML has no '{split}' entry: {data_path}")

    dataset_root = Path(data.get("path", data_path.parent))
    if not dataset_root.is_absolute():
        project_candidate = resolve_project_path(dataset_root)
        yaml_candidate = data_path.parent / dataset_root
        dataset_root = project_candidate if project_candidate.exists() else yaml_candidate

    split_entries = data[split]
    if isinstance(split_entries, (str, Path)):
        split_entries = [split_entries]

    image_paths: list[Path] = []
    for entry in split_entries:
        entry_path = Path(entry)
        if not entry_path.is_absolute():
            entry_path = dataset_root / entry_path
        if entry_path.is_dir():
            image_paths.extend(path for path in sorted(entry_path.rglob("*")) if path.suffix.lower() in IMAGE_SUFFIXES)
        elif entry_path.is_file() and entry_path.suffix.lower() == ".txt":
            for line in entry_path.read_text(encoding="utf-8").splitlines():
                image_path = Path(line.strip())
                if not image_path.is_absolute():
                    image_path = entry_path.parent / image_path
                image_paths.append(image_path)
        elif entry_path.is_file() and entry_path.suffix.lower() in IMAGE_SUFFIXES:
            image_paths.append(entry_path)

    raw_names = data.get("names", {})
    if isinstance(raw_names, list):
        class_names = {index: str(name) for index, name in enumerate(raw_names)}
    else:
        class_names = {int(index): str(name) for index, name in raw_names.items()}
    return image_paths, class_names


def _label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_indexes = [index for index, part in enumerate(parts) if part == "images"]
    if not image_indexes:
        raise ValueError(f"Cannot derive YOLO label path from image path: {image_path}")
    parts[image_indexes[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def _read_ground_truth(label_path: Path, image_width: int, image_height: int) -> list[EvalBox]:
    if not label_path.exists():
        return []
    boxes: list[EvalBox] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            class_id = int(float(parts[0]))
            center_x, center_y, box_width, box_height = map(float, parts[1:])
        except ValueError:
            continue
        x1 = (center_x - box_width / 2.0) * image_width
        y1 = (center_y - box_height / 2.0) * image_height
        x2 = (center_x + box_width / 2.0) * image_width
        y2 = (center_y + box_height / 2.0) * image_height
        if x2 > x1 and y2 > y1:
            boxes.append(EvalBox(class_id=class_id, xyxy=(x1, y1, x2, y2)))
    return boxes


def _prediction_boxes(result: Any) -> list[EvalBox]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    xyxy = boxes.xyxy.detach().cpu().numpy()
    class_ids = boxes.cls.detach().cpu().numpy()
    confidences = boxes.conf.detach().cpu().numpy()
    return [
        EvalBox(
            class_id=int(class_id),
            xyxy=tuple(float(value) for value in coordinates),
            confidence=float(confidence),
        )
        for coordinates, class_id, confidence in zip(xyxy, class_ids, confidences)
    ]


def _draw_labeled_box(
    image: np.ndarray,
    box: EvalBox,
    label: str,
    color: tuple[int, int, int],
) -> None:
    import cv2

    image_height, image_width = image.shape[:2]
    x1, y1, x2, y2 = box.xyxy
    start = (int(np.clip(round(x1), 0, image_width - 1)), int(np.clip(round(y1), 0, image_height - 1)))
    end = (int(np.clip(round(x2), 0, image_width - 1)), int(np.clip(round(y2), 0, image_height - 1)))
    thickness = max(round(min(image_width, image_height) / 500), 2)
    cv2.rectangle(image, start, end, color, thickness, cv2.LINE_AA)
    font_scale = max(min(image_width, image_height) / 1200.0, 0.5)
    (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_y = max(start[1], text_height + baseline + 2)
    cv2.rectangle(
        image,
        (start[0], text_y - text_height - baseline - 2),
        (min(start[0] + text_width + 4, image_width - 1), text_y + 2),
        color,
        -1,
    )
    cv2.putText(
        image,
        label,
        (start[0] + 2, text_y - baseline),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _box_payload(box: EvalBox, matched: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "class_id": box.class_id,
        "box_xyxy": [round(value, 3) for value in box.xyxy],
        "matched": matched,
    }
    if box.confidence is not None:
        payload["confidence"] = round(box.confidence, 6)
    return payload


class YOLOEvaluator:
    def __init__(
        self,
        config_path: str | Path = "yolo_detector/configs/predict.yaml",
        model_path: str | Path | None = None,
    ) -> None:
        self.config = load_yaml(config_path)
        configured_model = model_path if model_path is not None else self.config.get("model")
        if configured_model is None:
            raise ValueError("model_path is required when the config has no top-level 'model' value")
        self.model = load_yolo(resolve_project_path(configured_model).resolve())

    def data_path(self, override: str | Path | None = None) -> Path:
        configured_data = override if override is not None else self.config.get("data")
        if configured_data is None:
            raise ValueError("data is required when the config has no top-level 'data' value")
        return resolve_project_path(configured_data).resolve()

    def evaluate(self, data: str | Path | None = None, split: str = "val", **overrides: Any):
        predict_cfg = dict(self.config.get("predict", {}))
        predict_cfg.pop("box_padding_ratio", None)
        predict_cfg.pop("min_box_size", None)
        predict_cfg.update(overrides)
        return self.model.val(data=str(self.data_path(data)), split=split, **predict_cfg)

    def collect_validation_detections(
        self, data: str | Path, split: str, class_names: tuple[str, ...], *, observer=None, **overrides: Any
    ) -> list[dict]:
        """Capture the native validator's post-NMS boxes and ground truth on a single pass."""
        from ultralytics.models.yolo.detect import DetectionValidator
        from ultralytics.utils.metrics import box_iou as pairwise_box_iou

        records = []

        class RecordingValidator(DetectionValidator):
            def init_metrics(self, model):
                super().init_metrics(model)
                if observer is not None:
                    stack.enter_context(observer.observe(model))
                actual = tuple(str(self.names[index]) for index in range(len(self.names)))
                if tuple(name.casefold() for name in actual) != tuple(name.casefold() for name in class_names):
                    raise ValueError(f"Expected checkpoint classes in dataset order {class_names}, got {actual}")

            def update_metrics(self, preds, batch):
                for index, output in enumerate(preds):
                    ground_truth = self._prepare_batch(index, batch)
                    prediction = self._prepare_pred(output)
                    gt_boxes = ground_truth["bboxes"]
                    pred_boxes = prediction["bboxes"]
                    gt_wh = (gt_boxes[:, 2:] - gt_boxes[:, :2]).clamp(min=0)
                    records.append({
                        "image": str(batch["im_file"][index]),
                        "scores": prediction["conf"].detach().cpu().tolist(),
                        "classes": prediction["cls"].int().detach().cpu().tolist(),
                        "boxes": pred_boxes.detach().cpu().tolist(),
                        "gt_classes": ground_truth["cls"].int().detach().cpu().tolist(),
                        "gt_boxes": gt_boxes.detach().cpu().tolist(),
                        "gt_sizes": gt_wh.prod(dim=1).sqrt().detach().cpu().tolist(),
                        "iou": pairwise_box_iou(gt_boxes, pred_boxes).detach().cpu().tolist(),
                    })
                    if observer is not None:
                        records[-1].update(observer.fields(index, ground_truth))
                super().update_metrics(preds, batch)

        with ExitStack() as stack:
            self.evaluate(data=data, split=split, validator=RecordingValidator, **overrides)
        return records

    def export_badcases(
        self,
        output_dir: str | Path,
        data: str | Path | None = None,
        split: str = "val",
        confidence: float = 0.02,
        nms_iou: float = 0.7,
        match_iou: float = 0.5,
        image_size: int = 1280,
        device: str = "cuda:0",
    ) -> dict[str, Any]:
        import cv2

        if not 0.0 <= match_iou <= 1.0:
            raise ValueError("match_iou must be between 0 and 1")

        data_path = self.data_path(data)
        image_paths, class_names = _dataset_split(data_path, split)
        model_names = getattr(self.model, "names", {})
        if isinstance(model_names, list):
            model_names = {index: name for index, name in enumerate(model_names)}
        class_names = {**{int(index): str(name) for index, name in model_names.items()}, **class_names}

        output_path = Path(output_dir).expanduser().resolve()
        output_path.mkdir(parents=True, exist_ok=True)
        cases: list[dict[str, Any]] = []

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                raise OSError(f"Failed to read evaluation image: {image_path}")
            image_height, image_width = image.shape[:2]
            ground_truth = _read_ground_truth(_label_path(image_path), image_width, image_height)
            results = self.model.predict(
                source=str(image_path),
                conf=confidence,
                iou=nms_iou,
                imgsz=image_size,
                device=device,
                verbose=False,
            )
            predictions = _prediction_boxes(results[0]) if results else []
            matched_predictions, matched_ground_truth = match_predictions(predictions, ground_truth, match_iou)
            false_positive_count = len(predictions) - len(matched_predictions)
            false_negative_count = len(ground_truth) - len(matched_ground_truth)
            if false_positive_count == 0 and false_negative_count == 0:
                continue

            visualization = image.copy()
            for index, prediction in enumerate(predictions):
                matched = index in matched_predictions
                if matched:
                    continue
                class_name = class_names.get(prediction.class_id, str(prediction.class_id))
                label = f"PRED FP {class_name} {prediction.confidence:.3f}"
                _draw_labeled_box(visualization, prediction, label, (0, 0, 255))
            for index, gt_box in enumerate(ground_truth):
                matched = index in matched_ground_truth
                if matched:
                    continue
                class_name = class_names.get(gt_box.class_id, str(gt_box.class_id))
                label = f"GT FN {class_name}"
                _draw_labeled_box(visualization, gt_box, label, (0, 255, 255))

            output_file = output_path / f"{image_path.stem}_badcase.jpg"
            if not cv2.imwrite(str(output_file), visualization):
                raise OSError(f"Failed to write bad-case image: {output_file}")
            cases.append(
                {
                    "image": str(image_path),
                    "visualization": str(output_file),
                    "tp": len(matched_predictions),
                    "fp": false_positive_count,
                    "fn": false_negative_count,
                    "predictions": [
                        _box_payload(box, index in matched_predictions) for index, box in enumerate(predictions)
                    ],
                    "ground_truth": [
                        _box_payload(box, index in matched_ground_truth) for index, box in enumerate(ground_truth)
                    ],
                }
            )

        manifest = {
            "data": str(data_path),
            "split": split,
            "confidence": confidence,
            "nms_iou": nms_iou,
            "match_iou": match_iou,
            "images_evaluated": len(image_paths),
            "badcase_images": len(cases),
            "total_fp": sum(case["fp"] for case in cases),
            "total_fn": sum(case["fn"] for case in cases),
            "cases": cases,
        }
        manifest_path = output_path / "badcases.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"Bad cases: {len(cases)}/{len(image_paths)} images, "
            f"FP={manifest['total_fp']}, FN={manifest['total_fn']}"
        )
        print(f"Bad-case visualizations: {output_path}")
        print(f"Bad-case manifest: {manifest_path}")
        return manifest
