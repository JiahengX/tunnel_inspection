#!/usr/bin/env python3
"""Compare E0 and E2 validation metrics across deployment confidence thresholds."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.yolo.evaluator import YOLOEvaluator  # noqa: E402


DATA_PATH = Path("data/derived/yolo/augmented_4_nopipe/data.yaml")
DEFAULT_OUTPUT_ROOT = Path("outputs/yolo/eval/sweep")
DEFAULT_SWEEP_NAME = "conf_sweep_960"
DEFAULT_MODELS_ROOT = Path("outputs/yolo/runs")
CONFIDENCE_THRESHOLDS = (0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
CLASS_NAMES = ("Crack", "Spalling", "Water stain")
SPLIT = "val"
IMAGE_SIZE = 960
NMS_IOU = 0.5
DEVICE = "cuda:0"

CSV_FIELDS = (
    "model",
    "model_path",
    "conf",
    "precision",
    "recall",
    "f1",
    "map50",
    "map50_95",
    "crack_precision",
    "crack_recall",
    "spalling_precision",
    "spalling_recall",
    "water_stain_precision",
    "water_stain_recall",
    "background_fp_count",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--name", default=DEFAULT_SWEEP_NAME)
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    parser.add_argument(
        "--model-a",
        type=Path,
        required=True,
        help="First model weights, absolute or relative to --models-root.",
    )
    parser.add_argument(
        "--model-b",
        type=Path,
        required=True,
        help="Second model weights, absolute or relative to --models-root.",
    )
    parser.add_argument("--label-a", required=True)
    parser.add_argument("--label-b", required=True)
    return parser.parse_args()


def resolve_path(path: Path, base: Path = PROJECT_ROOT) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (base / path).resolve()


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def metrics_from_results(results: Any) -> dict[str, float | int]:
    """Extract exact-threshold P/R/F1 and background FP from Ultralytics' matrix."""
    confusion = getattr(results, "confusion_matrix", None)
    matrix = np.asarray(getattr(confusion, "matrix", None), dtype=np.float64)
    class_count = len(CLASS_NAMES)
    expected_shape = (class_count + 1, class_count + 1)
    if matrix.shape != expected_shape:
        raise ValueError(f"Expected confusion matrix shape {expected_shape}, got {matrix.shape}")

    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    output: dict[str, float | int] = {}
    field_prefixes = ("crack", "spalling", "water_stain")

    # Ultralytics stores rows as predicted classes and columns as true classes.
    # The final column is true background, so its first three cells are FP.
    for class_id, prefix in enumerate(field_prefixes):
        true_positive = float(matrix[class_id, class_id])
        false_positive = float(matrix[class_id, :].sum() - true_positive)
        false_negative = float(matrix[:, class_id].sum() - true_positive)
        precision = _safe_ratio(true_positive, true_positive + false_positive)
        recall = _safe_ratio(true_positive, true_positive + false_negative)
        f1 = _safe_ratio(2.0 * precision * recall, precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        output[f"{prefix}_precision"] = precision
        output[f"{prefix}_recall"] = recall

    box_metrics = getattr(results, "box", None)
    if box_metrics is None:
        raise ValueError("Ultralytics validation result has no box metrics")

    output.update(
        {
            "precision": float(np.mean(precisions)),
            "recall": float(np.mean(recalls)),
            "f1": float(np.mean(f1_scores)),
            "map50": float(box_metrics.map50),
            "map50_95": float(box_metrics.map),
            "background_fp_count": int(round(float(matrix[:class_count, class_count].sum()))),
        }
    )
    return output


def write_metrics(rows: list[dict[str, Any]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(
    rows: list[dict[str, Any]],
    model_names: tuple[str, ...],
    metric: str,
    ylabel: str,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    for model_name in model_names:
        model_rows = [row for row in rows if row["model"] == model_name]
        axis.plot(
            [row["conf"] for row in model_rows],
            [row[metric] for row in model_rows],
            marker="o",
            linewidth=2,
            label=model_name,
        )
    axis.set_xlabel("Confidence threshold")
    axis.set_ylabel(ylabel)
    axis.set_xticks(CONFIDENCE_THRESHOLDS)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.label_a == args.label_b:
        raise ValueError("--label-a and --label-b must be different")
    output_dir = resolve_path(args.output_root) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = resolve_path(DATA_PATH)
    models_root = resolve_path(args.models_root)
    models = {
        args.label_a: resolve_path(args.model_a, models_root),
        args.label_b: resolve_path(args.model_b, models_root),
    }
    rows: list[dict[str, Any]] = []

    for model_index, (model_name, model_path) in enumerate(models.items(), start=1):
        evaluator = YOLOEvaluator(model_path=model_path)
        model_slug = f"model_{model_index}"
        for confidence in CONFIDENCE_THRESHOLDS:
            run_name = f"{model_slug}_conf_{confidence:.2f}".replace(".", "p")
            results = evaluator.evaluate(
                data=data_path,
                split=SPLIT,
                imgsz=IMAGE_SIZE,
                device=DEVICE,
                conf=confidence,
                iou=NMS_IOU,
                project=str(output_dir / "ultralytics_runs"),
                name=run_name,
                exist_ok=True,
                plots=True,
                verbose=False,
            )
            row: dict[str, Any] = {
                "model": model_name,
                "model_path": str(model_path),
                "conf": confidence,
            }
            row.update(metrics_from_results(results))
            rows.append(row)
            write_metrics(rows, output_dir / "metrics.csv")
            print(
                f"{model_name} conf={confidence:.2f}: "
                f"P={row['precision']:.6f} R={row['recall']:.6f} "
                f"F1={row['f1']:.6f} background_fp={row['background_fp_count']}"
            )

    plots = (
        ("precision", "Macro precision", "precision_vs_conf.png"),
        ("recall", "Macro recall", "recall_vs_conf.png"),
        ("f1", "Macro F1", "f1_vs_conf.png"),
        ("background_fp_count", "Background false positives", "background_fp_vs_conf.png"),
        ("crack_recall", "Crack recall", "crack_recall_vs_conf.png"),
        ("spalling_recall", "Spalling recall", "spalling_recall_vs_conf.png"),
        ("water_stain_recall", "Water stain recall", "water_stain_recall_vs_conf.png"),
    )
    for metric, ylabel, filename in plots:
        plot_metric(rows, tuple(models), metric, ylabel, output_dir / filename)

    print(f"Confidence sweep results saved to: {output_dir}")


if __name__ == "__main__":
    main()
