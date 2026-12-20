#!/usr/bin/env python3
"""Compare YOLO detection and Recall diagnostics across confidence thresholds."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.dataset_config import AUGMENTED_DATA_YAML, CLASS_NAMES, SPLITS  # noqa: E402
from yolo_detector.yolo.evaluator import YOLOEvaluator, _dataset_split, _label_path, load_yaml  # noqa: E402
from yolo_detector.yolo.model_loader import resolve_run_checkpoint  # noqa: E402
from yolo_detector.yolo.recall_sweep import (  # noqa: E402
    CLASS_PREFIXES, ImageDetections, evaluate_threshold, recall_at_budgets,
)


DEFAULT_OUTPUT_ROOT = Path("outputs/yolo/eval/sweep")
DEFAULT_SWEEP_NAME = "conf_sweep_960"
DEFAULT_MODELS_ROOT = Path("outputs/yolo/runs")
PREDICT_CONFIG = PROJECT_ROOT / "yolo_detector/configs/predict.yaml"
CONFIDENCE_THRESHOLDS = (0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
DEFAULT_FPPI = (0.1, 0.5, 1.0)
CACHE_VERSION = 1

CSV_FIELDS = (
    "model", "model_path", "conf", "precision", "recall", "f1", "map50", "map50_95",
    "crack_precision", "crack_recall", "spalling_precision", "spalling_recall",
    "water_stain_precision", "water_stain_recall", "background_fp_count",
    "f2", "micro_precision", "micro_recall", "micro_f2", "tp_count", "fn_count",
    "wrong_class_fp_count", "total_fp_count", "fp_per_image", "gt_coverage",
    *(f"{prefix}_{metric}" for prefix in CLASS_PREFIXES for metric in ("f1", "f2", "gt_coverage")),
)
BUDGET_FIELDS = (
    "model", "budget_type", "budget", "conf", "tp_count", "total_fp_count", "fp_per_image",
    "recall", *(f"{prefix}_recall" for prefix in CLASS_PREFIXES),
)
SIZE_FIELDS = ("model", "conf", "class", "size", "gt_count", "tp_count", "covered_count", "recall", "gt_coverage")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--name", default=DEFAULT_SWEEP_NAME)
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--model-a", type=Path, help="First model weights for the legacy two-model interface.")
    parser.add_argument("--model-b", type=Path, help="Second model weights for the legacy two-model interface.")
    parser.add_argument("--label-a")
    parser.add_argument("--label-b")
    parser.add_argument(
        "--model", action="append", nargs=2, metavar=("LABEL", "WEIGHTS"),
        help="Add a model. Weights can be absolute or relative to --models-root. Repeat for each model.",
    )
    parser.add_argument("--data", type=Path, default=AUGMENTED_DATA_YAML)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.5, help="Minimum prediction-to-GT IoU.")
    parser.add_argument("--conf-floor", type=float, default=0.001, help="Native validation confidence floor for the cache.")
    parser.add_argument("--threshold", type=float, action="append", help="Confidence threshold to report. Repeat as needed.")
    parser.add_argument("--fppi", type=float, action="append", help="Budget in all false positives per image. Repeatable.")
    parser.add_argument("--fp-budget", type=int, action="append", help="Budget in all false positives on the split. Repeatable.")
    parser.add_argument(
        "--size-edges", type=float, nargs=2, default=(32, 96), metavar=("SMALL", "MEDIUM"),
        help="Size boundaries for sqrt(GT box area), in resized evaluation pixels.",
    )
    parser.add_argument("--cache-dir", type=Path, help="Defaults to prediction_cache under --output-root.")
    args = parser.parse_args(argv)
    legacy = (args.model_a, args.model_b, args.label_a, args.label_b)
    if args.model is not None:
        if any(value is not None for value in legacy):
            parser.error("use either --model or the legacy --model-a/--model-b/--label-a/--label-b flags")
        args.models = [(label, Path(path)) for label, path in args.model]
    elif all(value is not None for value in legacy):
        args.models = [(args.label_a, args.model_a), (args.label_b, args.model_b)]
    else:
        parser.error("provide --model LABEL WEIGHTS or all four legacy model/label flags")
    labels = [label for label, _ in args.models]
    if any(not label.strip() for label in labels) or len(set(labels)) != len(labels):
        parser.error("model labels must be non-empty and unique")

    args.thresholds = tuple(sorted(set(args.threshold or CONFIDENCE_THRESHOLDS)))
    if not 0 <= args.conf_floor < 1 or not all(args.conf_floor <= value <= 1 for value in args.thresholds):
        parser.error("confidence thresholds must be in [--conf-floor, 1], and the floor must be in [0, 1)")
    if not (0 < args.match_iou <= 1 and 0 <= args.nms_iou <= 1):
        parser.error("--match-iou must be in (0, 1] and --nms-iou in [0, 1]")
    if args.imgsz <= 0 or args.batch <= 0:
        parser.error("--imgsz and --batch must be positive")
    if not (0 < args.size_edges[0] < args.size_edges[1] < math.inf):
        parser.error("--size-edges must be positive, finite, and increasing")
    fppi = args.fppi if args.fppi is not None else DEFAULT_FPPI
    fp_counts = args.fp_budget or ()
    if any(not math.isfinite(value) or value < 0 for value in fppi) or any(value < 0 for value in fp_counts):
        parser.error("false-positive budgets must be finite and non-negative")
    args.budgets = [("fp_per_image", value) for value in dict.fromkeys(fppi)]
    args.budgets += [("total_fp", value) for value in dict.fromkeys(fp_counts)]
    return args


def resolve_path(path: Path, base: Path = PROJECT_ROOT) -> Path:
    return (base / path.expanduser()).resolve()


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fingerprint(payload: dict | list) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def dataset_fingerprint(paths: list[Path]) -> str:
    manifest = []
    for image in paths:
        if not image.is_file():
            raise FileNotFoundError(f"Missing split image: {image}")
        stat = image.stat()
        label = _label_path(image)
        manifest.append((str(image), stat.st_size, stat.st_mtime_ns, sha256(label) if label.is_file() else None))
    return fingerprint(manifest)


def write_cache(path: Path, records: list[dict]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as file:
            json.dump(records, file, separators=(",", ":"), allow_nan=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_cached_split(records: list[dict], image_paths: list[Path]) -> None:
    expected = Counter(path.resolve() for path in image_paths)
    observed = Counter(Path(record["image"]).resolve() for record in records)
    if observed != expected:
        raise ValueError(
            f"Validator split differs from the dataset manifest: expected {len(image_paths)} images, "
            f"observed {len(records)}. Check missing, unsupported or corrupt dataset images."
        )


def load_predictions(
    model: Path, data: Path, image_paths: list[Path], cache_dir: Path,
    cache_settings: dict, native_args: dict, native_output: Path, *, observer=None,
) -> tuple[list[dict], Path, bool]:
    key = fingerprint({"model_sha256": sha256(model), **cache_settings})
    cache_path = cache_dir / f"{key}.json.gz"
    if cache_path.is_file():
        try:
            with gzip.open(cache_path, "rt", encoding="utf-8") as file:
                records = json.load(file)
            validate_cached_split(records, image_paths)
        except (OSError, EOFError, TypeError, KeyError, ValueError) as error:
            print(f"Ignoring prediction cache {cache_path.name}: {error}", file=sys.stderr)
        else:
            return records, cache_path, True

    evaluator = YOLOEvaluator(PREDICT_CONFIG, model_path=model)
    records = evaluator.collect_validation_detections(
        data, cache_settings["split"], CLASS_NAMES,
        project=str(native_output.parent), name=native_output.name, exist_ok=False,
        **({"observer": observer} if observer is not None else {}), **native_args,
    )
    validate_cached_split(records, image_paths)
    write_cache(cache_path, records)
    return records, cache_path, False


def write_csv(rows: list[dict], path: Path, fieldnames: tuple) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_metric(rows: list[dict], model_names: tuple[str, ...], metric: str, ylabel: str, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    for model_name in model_names:
        model_rows = [row for row in rows if row["model"] == model_name]
        axis.plot(
            [row["conf"] for row in model_rows], [row[metric] for row in model_rows],
            marker="o", linewidth=2, label=model_name,
        )
    axis.set_xlabel("Confidence threshold")
    axis.set_ylabel(ylabel)
    thresholds = sorted({row["conf"] for row in rows})
    if len(thresholds) <= 12:
        axis.set_xticks(thresholds)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    from ultralytics import __version__

    args = parse_args()
    output_root = resolve_path(args.output_root)
    desired_output = output_root / args.name
    desired_output.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = resolve_path(args.cache_dir) if args.cache_dir else output_root / "prediction_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path = resolve_path(args.data)
    image_paths, class_names = _dataset_split(data_path, args.split)
    if class_names != dict(enumerate(CLASS_NAMES)) or not image_paths:
        raise ValueError(f"Expected a non-empty split with dataset categories {CLASS_NAMES} in class-ID order")
    models_root = resolve_path(args.models_root)
    models = {label: resolve_run_checkpoint(resolve_path(path, models_root)).resolve() for label, path in args.models}
    for path in models.values():
        if not path.is_file():
            raise FileNotFoundError(f"Model weights not found: {path}")

    native_args = {
        "imgsz": args.imgsz, "batch": args.batch, "device": args.device,
        "conf": args.conf_floor, "iou": args.nms_iou,
        "plots": False, "verbose": False, "save_json": False, "save_txt": False,
    }
    cache_settings = {
        "schema": CACHE_VERSION, "ultralytics": __version__, "data": str(data_path),
        "data_sha256": sha256(data_path), "split": args.split, "dataset_sha256": dataset_fingerprint(image_paths),
        "predict_config": load_yaml(PREDICT_CONFIG), "native_args": native_args,
    }
    try:
        desired_output.mkdir(exist_ok=False)
    except FileExistsError:
        output_dir = Path(tempfile.mkdtemp(prefix=f"{desired_output.name}-", dir=desired_output.parent))
    else:
        output_dir = desired_output

    rows, size_rows, budget_rows, matrices, cache_info = [], [], [], [], []
    for index, (label, model) in enumerate(models.items(), start=1):
        predictions, cache_path, reused = load_predictions(
            model, data_path, image_paths, cache_dir, cache_settings, native_args,
            output_dir / "ultralytics_runs" / f"model_{index}",
        )
        print(f"{label}: {'reused' if reused else 'created'} {cache_path.name} ({len(predictions)} images)")
        cache_info.append({"model": label, "cache": str(cache_path), "reused": reused})
        images = [ImageDetections.from_record(record, args.match_iou) for record in predictions]
        for confidence in args.thresholds:
            metrics, matrix, sizes = evaluate_threshold(images, confidence, args.match_iou, args.size_edges)
            rows.append({"model": label, "model_path": str(model), "conf": confidence, **metrics})
            size_rows.extend({"model": label, "conf": confidence, **size} for size in sizes)
            matrices.append({"model": label, "conf": confidence, "matrix": matrix})
            print(
                f"{label} conf={confidence:g} P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
                f"F2={metrics['f2']:.4f} Coverage={metrics['gt_coverage']:.4f} "
                f"FP={metrics['total_fp_count']} (background={metrics['background_fp_count']}, "
                f"wrong class={metrics['wrong_class_fp_count']})"
            )
        budget_rows.extend({"model": label, **point} for point in recall_at_budgets(images, args.conf_floor, args.budgets))
        write_csv(rows, output_dir / "metrics.csv", CSV_FIELDS)

    write_csv(size_rows, output_dir / "size_buckets.csv", SIZE_FIELDS)
    write_csv(budget_rows, output_dir / "recall_at_fp_budget.csv", BUDGET_FIELDS)
    write_json(output_dir / "confusion_matrices.json", {
        "labels": [*CLASS_NAMES, "background"], "rows": "predicted", "columns": "true", "matrices": matrices,
    })
    write_json(output_dir / "settings.json", {
        "cache_settings": cache_settings, "prediction_caches": cache_info, "image_count": len(image_paths),
        "thresholds": args.thresholds, "match_iou": args.match_iou, "size_edges": args.size_edges,
        "budgets": args.budgets,
        "confidence_rule": "score > threshold",
        "matching_rule": "Same-class descending-IoU greedy pass, then wrong-class attribution on unmatched boxes",
        "ap_rule": "Native Ultralytics AP reconstructed from cache at each confidence threshold",
        "fp_rule": "All unmatched or wrong-class detections; includes duplicates",
        "coverage_rule": "A GT is covered by any retained detection with IoU >= match_iou, regardless of class",
        "size_rule": "sqrt(GT box area) in resized evaluation pixels; upper bounds are exclusive",
        "budget_rule": "Best micro Recall under budget across observed score boundaries; ties favor lower FP then higher confidence",
    })

    plots = (
        ("precision", "Macro precision", "precision_vs_conf.png"),
        ("recall", "Macro recall", "recall_vs_conf.png"),
        ("f1", "Macro F1", "f1_vs_conf.png"),
        ("f2", "Macro F2", "f2_vs_conf.png"),
        ("background_fp_count", "Background false positives", "background_fp_vs_conf.png"),
        ("total_fp_count", "All false positives", "total_fp_vs_conf.png"),
        ("gt_coverage", "GT coverage", "gt_coverage_vs_conf.png"),
        ("crack_recall", "Crack recall", "crack_recall_vs_conf.png"),
        ("spalling_recall", "Spalling recall", "spalling_recall_vs_conf.png"),
        ("water_stain_recall", "Water stain recall", "water_stain_recall_vs_conf.png"),
    )
    for metric, ylabel, filename in plots:
        plot_metric(rows, tuple(models), metric, ylabel, output_dir / filename)

    print(f"Confidence sweep results saved to: {output_dir}")


if __name__ == "__main__":
    main()
