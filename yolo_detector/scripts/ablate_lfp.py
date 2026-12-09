#!/usr/bin/env python3
"""Evaluate inference-only LFP ablations from one trained checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.dataset_config import AUGMENTED_DATA_YAML, CLASS_NAMES, SPLITS
from yolo_detector.yolo.evaluator import YOLOEvaluator, load_yaml, resolve_project_path
from yolo_detector.yolo.lfp import LFP
from yolo_detector.yolo.model_loader import resolve_run_checkpoint


DEFAULT_MODEL = Path("outputs/yolo/runs/p2_mapped_lfp/weights/best.pt")
PREDICT_CONFIG = PROJECT_ROOT / "yolo_detector/configs/predict.yaml"
OUTPUT_ROOT = PROJECT_ROOT / "outputs/yolo/analysis/lfp_ablation"
GROUPS = ("original", "no_gaussian", "no_attention", "bypass_p2", "bypass_p5", "bypass_all")
LATERALS = {11: ("P2", 2), 12: ("P3", 4), 13: ("P4", 6), 14: ("P5", 10)}
BYPASS = {"bypass_p2": (11,), "bypass_p5": (14,), "bypass_all": tuple(LATERALS)}
METRICS = ("precision", "recall", "map50", "map50_95")
LABELS = ("Precision", "Recall", "mAP50", "mAP50-95")
SCOPES = ("overall", *CLASS_NAMES)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=AUGMENTED_DATA_YAML)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", help="Override the device in predict.yaml, e.g. cuda:0 or cpu.")
    parser.add_argument(
        "--group", choices=GROUPS,
        help="Run one ablation plus its original control. Without this flag, run all six groups.",
    )
    parser.add_argument(
        "--baseline-summary", type=Path,
        help="Reuse original from a matching summary.json and evaluate only the selected non-original group.",
    )
    args = parser.parse_args(argv)
    if args.imgsz <= 0 or args.batch <= 0:
        parser.error("--imgsz and --batch must be positive")
    if args.baseline_summary and args.group in (None, "original"):
        parser.error("--baseline-summary requires --group with a non-original ablation")
    return args


def find_lfp_layers(model) -> dict[int, LFP]:
    layers = {}
    for index, (scale, source) in LATERALS.items():
        if index >= len(model.model):
            raise ValueError(f"Checkpoint is missing L{index}, the {scale} LFP lateral")
        layer = model.model[index]
        if not isinstance(layer, LFP) or getattr(layer, "f", None) != source:
            raise ValueError(f"L{index} must be a {scale} LFP fed by L{source}")
        layers[index] = layer
    return layers


def identity_output(_module, inputs, _output):
    return inputs[0]


def unit_attention(_module, _inputs, output):
    return torch.ones_like(output)


@contextmanager
def apply_ablation(layers: dict[int, LFP], group: str):
    """Change only this group's in-memory behavior and always undo the change."""
    if group not in GROUPS:
        raise ValueError(f"Unknown LFP ablation: {group}")
    with ExitStack() as cleanup:
        if group == "no_gaussian":
            for layer in layers.values():
                cleanup.callback(setattr, layer, "gate", layer.gate)
                layer.gate = 0.0
        elif group == "no_attention":
            for layer in layers.values():
                handle = layer.attention.register_forward_hook(unit_attention)
                cleanup.callback(handle.remove)
        else:
            for index in BYPASS.get(group, ()):
                handle = layers[index].register_forward_hook(identity_output)
                cleanup.callback(handle.remove)
        yield


def metric_values(values) -> dict:
    values = [float(value) for value in values]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Non-finite detection metrics: {values}")
    return dict(zip(METRICS, values, strict=True))


def collect_metrics(results) -> dict:
    names = results.names
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    ids = {str(name).strip().casefold(): int(index) for index, name in names.items()}
    if any(name.casefold() not in ids for name in CLASS_NAMES):
        raise ValueError(f"Expected detection categories {CLASS_NAMES}, got {names}")
    ap_rows = {int(class_id): row for row, class_id in enumerate(results.ap_class_index)}
    metrics = {"overall": metric_values(results.mean_results())}
    for name in CLASS_NAMES:
        row = ap_rows.get(ids[name.casefold()])
        metrics[name] = (
            metric_values(results.class_result(row)) if row is not None
            else dict.fromkeys(METRICS)
        )
    return metrics


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_group(group: str, run_dir: Path, settings: dict) -> dict:
    evaluator = YOLOEvaluator(PREDICT_CONFIG, model_path=settings["model"])
    layers = find_lfp_layers(evaluator.model.model)
    with apply_ablation(layers, group):
        lfp = {
            f"L{index}": {
                "scale": LATERALS[index][0],
                "gate": float(layer.gate),
                "sigma": float(layer.gaussian.sigma.detach().cpu()),
                "bypassed": index in BYPASS.get(group, ()),
                "unit_attention": group == "no_attention",
            }
            for index, layer in layers.items()
        }
        results = evaluator.evaluate(
            data=settings["data"], split=settings["split"], imgsz=settings["imgsz"],
            batch=settings["batch"], device=settings["device"],
            project=str(run_dir), name=group, exist_ok=False,
        )
    metrics = collect_metrics(results)
    group_dir = run_dir / group
    group_dir.mkdir(exist_ok=True)
    raw_path = group_dir / "eval_results.json"
    raw = {
        "group": group,
        "settings": settings,
        "lfp": lfp,
        "metrics": metrics,
        "ultralytics_results": {key: float(value) for key, value in results.results_dict.items()},
        "ap_class_index": [int(index) for index in results.ap_class_index],
    }
    if results.nt_per_class is not None:
        raw["objects_per_class_id"] = results.nt_per_class.tolist()
    if results.confusion_matrix is not None:
        raw["confusion_matrix"] = results.confusion_matrix.matrix.tolist()
    write_json(raw_path, raw)
    return {"metrics": metrics, "eval_results": str(raw_path)}


def calculate_deltas(groups: dict) -> None:
    reference = groups["original"]["metrics"]
    for result in groups.values():
        result["delta_pp"] = {}
        for scope, values in result["metrics"].items():
            result["delta_pp"][scope] = {
                key: None if value is None or reference[scope][key] is None else 100 * (value - reference[scope][key])
                for key, value in values.items()
            }


def save_csv(path: Path, groups: dict) -> None:
    fields = ["group", "class", *METRICS, *(f"{key}_delta_pp" for key in METRICS)]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for group, result in groups.items():
            for scope in SCOPES:
                writer.writerow({
                    "group": group, "class": scope, **result["metrics"][scope],
                    **{f"{key}_delta_pp": value for key, value in result["delta_pp"][scope].items()},
                })


def save_comparison(path: Path, groups: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    positions = np.arange(len(groups))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, scope in zip(axes.flat, SCOPES):
        for index, (key, label) in enumerate(zip(METRICS, LABELS)):
            values = [result["delta_pp"][scope][key] for result in groups.values()]
            ax.bar(positions + (index - 1.5) * 0.18, np.asarray(values, dtype=float), width=0.17, label=label)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set(title=scope, ylabel="Change vs original (pp)", xticks=positions, xticklabels=list(groups))
        ax.tick_params(axis="x", labelrotation=20)
    axes[0, 0].legend(ncols=2, fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def print_tables(groups: dict, output_dir: Path) -> None:
    for title, columns in (
        ("Overall (%) and change vs original (pp)", [("overall", key, label) for key, label in zip(METRICS, LABELS)]),
        ("Per-class mAP50 (%) and change vs original (pp)", [(name, "map50", name) for name in CLASS_NAMES]),
    ):
        print(f"\n{title}")
        print(f"{'Group':<16}" + "".join(f"{label:>20}" for _, _, label in columns))
        for group, result in groups.items():
            cells = []
            for scope, key, _ in columns:
                value = result["metrics"][scope][key]
                delta = result["delta_pp"][scope][key]
                cell = "—" if value is None else f"{100 * value:.2f}"
                if delta is not None:
                    cell += f" ({delta:+.2f})"
                cells.append(cell)
            print(f"{group:<16}" + "".join(f"{cell:>20}" for cell in cells))
    print(f"\nResults saved to {output_dir}")


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    from ultralytics import __version__

    args = parse_args()
    model = resolve_run_checkpoint(resolve_project_path(args.model)).resolve()
    data = resolve_project_path(args.data).resolve()
    if model.suffix.lower() != ".pt":
        raise ValueError("--model must point to a trained .pt checkpoint")
    predict = load_yaml(PREDICT_CONFIG)["predict"]
    settings = {
        "model": str(model), "model_sha256": file_sha256(model),
        "data": str(data), "data_yaml_sha256": file_sha256(data),
        "split": args.split, "imgsz": args.imgsz, "batch": args.batch,
        "device": args.device if args.device is not None else predict.get("device"),
        "predict_config": predict, "ultralytics_version": __version__,
    }
    groups = {}
    baseline_summary = None
    if args.baseline_summary is not None:
        baseline_summary = resolve_project_path(args.baseline_summary).resolve()
        saved = json.loads(baseline_summary.read_text(encoding="utf-8"))
        if saved.get("settings") != settings or "original" not in saved.get("groups", {}):
            raise ValueError("--baseline-summary must contain original from the same checkpoint and evaluation settings")
        groups["original"] = saved["groups"]["original"]
    if args.group is None:
        selected = GROUPS
    elif args.group == "original" or baseline_summary is not None:
        selected = (args.group,)
    else:
        selected = ("original", args.group)
    output_dir = OUTPUT_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir.mkdir(parents=True, exist_ok=False)
    for group in selected:
        groups[group] = evaluate_group(group, output_dir, settings)
    calculate_deltas(groups)
    write_json(output_dir / "summary.json", {
        "settings": settings,
        "baseline_summary": str(baseline_summary) if baseline_summary else None,
        "metric_units": "Scores are fractions; delta_pp values are percentage points vs original.",
        "notes": [
            "Native Ultralytics detection metrics, matching evaluate.py.",
            "Missing class metrics are null.",
            "no_attention changes the input coefficient distribution of Gaussian filtering.",
            "Hook bypass keeps the internal LFP computation and uses the trained LFP checkpoint.",
        ],
        "groups": groups,
    })
    save_csv(output_dir / "summary.csv", groups)
    save_comparison(output_dir / "comparison.png", groups)
    print_tables(groups, output_dir)


if __name__ == "__main__":
    main()
