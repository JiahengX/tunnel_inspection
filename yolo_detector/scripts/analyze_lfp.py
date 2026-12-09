#!/usr/bin/env python3
"""Analyze the LFP gate on every image of a dataset split without training."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from torch import Tensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics.data.augment import LetterBox

from yolo_detector.dataset_config import AUGMENTED_DATA_YAML, SPLITS
from yolo_detector.yolo.evaluator import _dataset_split, resolve_project_path
from yolo_detector.yolo.lfp import LFP, haar_dwt
from yolo_detector.yolo.model_loader import load_yolo, resolve_run_checkpoint


DEFAULT_MODEL = Path("outputs/yolo/runs/p2_mapped_lfp/weights/best.pt")
OUTPUT_ROOT = PROJECT_ROOT / "outputs/yolo/analysis/p2_mapped_lfp"
LAYERS = {11: "P2", 12: "P3", 13: "P4", 14: "P5"}
BANDS = ("LH", "HL", "HH")
QUANTILES = (1, 5, 25, 50, 75, 90, 95, 99)
LOG_EDGES = np.linspace(-46, 39, 1701)  # All positive finite FP32 magnitudes.
ATTENTION_EDGES = np.linspace(0, 1, 501)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=AUGMENTED_DATA_YAML)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", help="PyTorch device, e.g. cuda:0 or cpu. Defaults to CUDA when available.")
    args = parser.parse_args()
    if args.imgsz <= 0 or args.batch <= 0:
        parser.error("--imgsz and --batch must be positive")
    return args


class Distribution:
    """Stream population moments and fixed-bin histograms over every scalar."""

    def __init__(self, *, logarithmic: bool = True, signed: bool = False) -> None:
        self.logarithmic = logarithmic
        self.signed = signed
        self.edges = LOG_EDGES if logarithmic else ATTENTION_EDGES
        self.count = 0
        self.totals: Tensor | None = None
        self.histogram: Tensor | None = None

    def update(self, values: Tensor) -> Tensor:
        self.count += values.numel()
        magnitudes = values.abs() if self.logarithmic else values
        coordinates = magnitudes.log10() if self.logarithmic else magnitudes
        bounds = dict(bins=len(self.edges) - 1, min=float(self.edges[0]), max=float(self.edges[-1]))
        hist = torch.histc(coordinates, **bounds).to(torch.int64)
        if self.signed:
            negative = coordinates.masked_fill(values >= 0, -math.inf)
            hist = torch.stack((hist, torch.histc(negative, **bounds).to(torch.int64)))

        energy = values.square().sum(dtype=torch.float64)
        totals = torch.stack((magnitudes.sum(dtype=torch.float64), energy, values.sum(dtype=torch.float64)))
        if self.histogram is None:
            self.histogram, self.totals = hist, totals
        else:
            self.histogram += hist
            self.totals += totals
        return energy

    def snapshot(self) -> dict:
        if not self.count:
            raise RuntimeError("No values were observed by a distribution hook")
        absolute_sum, sum_squares, signed_sum = self.totals.cpu().tolist()
        if not all(math.isfinite(value) for value in (absolute_sum, sum_squares, signed_sum)):
            raise ValueError("LFP produced non-finite coefficients or attention values")
        counts = self.histogram.cpu().numpy()
        negative_counts = counts[1] if self.signed else None
        counts = counts[0] if self.signed else counts
        zero_count = self.count - int(counts.sum()) if self.logarithmic else 0
        if counts.sum() + zero_count != self.count or zero_count < 0:
            raise ValueError("Histogram counts do not match the number of observed values")
        cumulative = counts.cumsum() + zero_count
        quantiles = {}
        for percentile in QUANTILES:
            rank = (self.count - 1) * percentile / 100
            value = 0.0
            if rank >= zero_count:
                index = int(np.searchsorted(cumulative, rank, side="right"))
                start = cumulative[index] - counts[index]
                fraction = (rank - start) / counts[index]
                coordinate = self.edges[index] + fraction * (self.edges[index + 1] - self.edges[index])
                value = float(10.0**coordinate if self.logarithmic else coordinate)
            quantiles[f"p{percentile:02d}"] = value

        mean = absolute_sum / self.count
        mean_square = sum_squares / self.count
        result = {
            "count": self.count,
            "mean": mean,
            "std": math.sqrt(max(0.0, mean_square - mean * mean)),
            "quantiles": quantiles,
            "histogram_counts": counts.tolist(),
        }
        if self.logarithmic:
            result["zero_count"] = zero_count
        if negative_counts is not None:
            signed_mean = signed_sum / self.count
            result["signed_mean"] = signed_mean
            result["signed_std"] = math.sqrt(max(0.0, mean_square - signed_mean * signed_mean))
            result["negative_magnitude_histogram_counts"] = negative_counts.tolist()
        return result


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


@dataclass
class BandStats:
    raw: Distribution = field(default_factory=Distribution)
    weighted: Distribution = field(default_factory=lambda: Distribution(signed=True))
    totals: Tensor | None = None

    def update(self, raw: Tensor, weighted: Tensor, smoothed: Tensor, gate: float) -> None:
        raw_energy = self.raw.update(raw)
        weighted_energy = self.weighted.update(weighted)
        mask = weighted.abs() < gate
        filtered_energy = torch.where(mask, weighted, 0.0).square().sum(dtype=torch.float64)
        final_energy = torch.where(mask, smoothed, weighted).square().sum(dtype=torch.float64)
        totals = torch.stack((mask.sum(), raw_energy, weighted_energy, filtered_energy, final_energy))
        if self.totals is None:
            self.totals = totals
        else:
            self.totals += totals

    def snapshot(self) -> dict:
        raw = self.raw.snapshot()
        weighted = self.weighted.snapshot()
        selected, raw_energy, weighted_energy, selected_energy, final_energy = self.totals.cpu().tolist()
        if not all(math.isfinite(value) for value in (raw_energy, weighted_energy, selected_energy, final_energy)):
            raise ValueError("LFP produced non-finite energy")
        return {
            "raw_abs": raw,
            "weighted_abs": weighted,
            "filtered_count": int(selected),
            "filtered_fraction": ratio(selected, weighted["count"]),
            "filtered_weighted_energy_fraction": ratio(selected_energy, weighted_energy),
            "raw_energy": raw_energy,
            "weighted_energy": weighted_energy,
            "filtered_weighted_energy": selected_energy,
            "final_energy": final_energy,
            "attention_energy_delta": weighted_energy - raw_energy,
            "attention_energy_retention": ratio(weighted_energy, raw_energy),
            "gaussian_energy_delta": final_energy - weighted_energy,
            "gaussian_energy_retention": ratio(final_energy, weighted_energy),
            "final_energy_retention": ratio(final_energy, raw_energy),
        }


class LFPStats:
    def __init__(self, layer: LFP) -> None:
        self.gate = float(layer.gate)
        self.sigma = float(layer.gaussian.sigma.detach().cpu())
        self.attention = Distribution(logarithmic=False)
        self.bands = {name: BandStats() for name in BANDS}
        self.images = 0
        self.input: Tensor | None = None
        self.handles = (
            layer.register_forward_pre_hook(self.capture_input),
            layer.attention.register_forward_hook(self.capture_attention),
            layer.gaussian.register_forward_hook(self.capture_high),
        )

    def capture_input(self, _module, inputs) -> None:
        self.input = inputs[0].detach()

    def capture_attention(self, _module, _inputs, output) -> None:
        self.attention.update(output.detach())

    def capture_high(self, _module, inputs, output) -> None:
        x, self.input = self.input, None
        if x is None:
            raise RuntimeError("Gaussian hook fired without an LFP input")
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        _, raw = haar_dwt(x)
        weighted = inputs[0].detach()
        smoothed = output.detach().to(weighted.dtype)
        self.images += weighted.shape[0]
        for index, band in enumerate(self.bands.values()):
            band.update(raw[:, :, index], weighted[:, :, index], smoothed[:, :, index], self.gate)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.input = None

    def snapshot(self, expected_images: int) -> dict:
        if self.images != expected_images:
            raise RuntimeError(f"LFP observed {self.images} images, expected {expected_images}")
        return {
            "images": self.images,
            "gate": self.gate,
            "sigma": self.sigma,
            "attention": self.attention.snapshot(),
            "bands": {name: stats.snapshot() for name, stats in self.bands.items()},
        }


def prepare_image(path: Path, letterbox: LetterBox) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Could not decode dataset image: {path}")
    return letterbox(image=bgr)[..., ::-1].transpose(2, 0, 1)


def analyze(args: argparse.Namespace) -> dict:
    model_path = resolve_run_checkpoint(resolve_project_path(args.model))
    data_path = resolve_project_path(args.data)
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {model_path}")
    if model_path.suffix.lower() != ".pt":
        raise ValueError("--model must point to a .pt checkpoint")
    image_paths, _ = _dataset_split(data_path, args.split)
    image_paths = list(dict.fromkeys(image_paths))
    if not image_paths:
        raise ValueError(f"No images in split {args.split!r} of {data_path}")

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = load_yolo(model_path).model.to(device).float().eval()
    stride = int(model.stride.max())
    if args.imgsz % stride:
        raise ValueError(f"--imgsz must be divisible by model stride {stride}")
    for index in LAYERS:
        if index >= len(model.model) or not isinstance(model.model[index], LFP):
            raise ValueError(f"Expected an LFP module at L{index} in {model_path}")
    letterbox = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False, stride=stride)
    collectors = {index: LFPStats(model.model[index]) for index in LAYERS}
    try:
        # Direct eval forwards bypass predictor warmup and consume only real split images.
        with torch.inference_mode():
            for start in range(0, len(image_paths), args.batch):
                paths = image_paths[start:start + args.batch]
                batch = np.stack([prepare_image(path, letterbox) for path in paths])
                images = torch.from_numpy(batch).to(device=device, dtype=torch.float32).div_(255)
                model(images)
    finally:
        for collector in collectors.values():
            collector.close()
    return {
        "model": str(model_path),
        "data": str(data_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "device": str(device),
        "batch": args.batch,
        "images": len(image_paths),
        "warmup_batches": 0,
        "preprocessing": "Square Ultralytics LetterBox, RGB in [0,1], FP32 eval forwards",
        "statistics": {
            "energy": "Sum of squared coefficients across the entire split",
            "spread": "Population standard deviation",
            "quantiles": "Approximate, interpolated within fixed bins; zero magnitudes counted separately",
            "attention": "One shared spatial map per scale, reported once per layer",
            "gate": "Fraction and selected energy use abs(weighted coefficient) < gate",
            "signed_weighted_histogram": "Positive bin counts equal magnitude counts minus negative counts",
            "magnitude_edges": (10.0**LOG_EDGES).tolist(),
            "attention_edges": ATTENTION_EDGES.tolist(),
        },
        "layers": [
            {"layer": f"L{index}", "scale": LAYERS[index], **collectors[index].snapshot(len(image_paths))}
            for index in LAYERS
        ],
    }


def save_csv(path: Path, layers: list[dict]) -> None:
    rows = []
    for layer in layers:
        for band, values in layer["bands"].items():
            row = {key: layer[key] for key in ("layer", "scale", "images", "gate", "sigma")}
            row["band"] = band
            for prefix, distribution in (
                ("raw_abs", values["raw_abs"]),
                ("attention", layer["attention"]),
                ("weighted_abs", values["weighted_abs"]),
            ):
                for key in ("count", "mean", "std"):
                    row[f"{prefix}_{key}"] = distribution[key]
                for percentile, value in distribution["quantiles"].items():
                    row[f"{prefix}_{percentile}"] = value
            row["weighted_signed_mean"] = values["weighted_abs"]["signed_mean"]
            row["weighted_signed_std"] = values["weighted_abs"]["signed_std"]
            row.update({key: value for key, value in values.items() if key not in {"raw_abs", "weighted_abs"}})
            rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plots(output_dir: Path, layers: list[dict]) -> None:
    magnitude_edges = 10.0**LOG_EDGES
    fig, axes = plt.subplots(len(layers), len(BANDS), figsize=(13, 10), layout="constrained")
    for row, layer in zip(axes, layers):
        for ax, band in zip(row, BANDS):
            stats = layer["bands"][band]
            occupied = np.zeros(len(LOG_EDGES) - 1, dtype=bool)
            for key, label in (("raw_abs", "Raw"), ("weighted_abs", "Attention-weighted")):
                distribution = stats[key]
                counts = np.asarray(distribution["histogram_counts"])
                occupied |= counts > 0
                zeros = distribution["zero_count"] / distribution["count"]
                ax.stairs(counts / distribution["count"], magnitude_edges, label=f"{label} (zero {zeros:.1%})")
            gate = layer["gate"]
            if gate > 0:
                ax.axvline(gate, color="black", linestyle="--", linewidth=1, label="Gate")
            nonempty = np.flatnonzero(occupied)
            if nonempty.size:
                lo, hi = magnitude_edges[nonempty[0]], magnitude_edges[nonempty[-1] + 1]
                if gate > 0:
                    lo, hi = min(lo, gate / 1.1), max(hi, gate * 1.1)
                ax.set_xlim(lo, hi)
            ax.set(xscale="log", title=f"{layer['layer']} {layer['scale']} · {band}")
            ax.legend(fontsize=7)
    fig.supxlabel("Absolute high-frequency coefficient")
    fig.supylabel("Fraction of all coefficients per bin")
    fig.savefig(output_dir / "coefficient_histograms.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for layer in layers:
        attention = layer["attention"]
        ax.stairs(np.asarray(attention["histogram_counts"]) / attention["count"], ATTENTION_EDGES, label=layer["scale"])
    ax.set(xlabel="Attention weight", ylabel="Fraction of weights per bin", xlim=(0, 1))
    ax.legend()
    fig.savefig(output_dir / "attention_histograms.png", dpi=160)
    plt.close(fig)

    metrics = (
        ("filtered_fraction", "Coefficients selected by gate"),
        ("filtered_weighted_energy_fraction", "Weighted energy selected by gate"),
        ("attention_energy_retention", "Energy after / before attention"),
        ("gaussian_energy_retention", "Energy after / before Gaussian gate"),
        ("final_energy_retention", "Final / raw high-frequency energy"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    positions = np.arange(len(layers))
    for ax, (key, title) in zip(axes.flat, metrics):
        for index, band in enumerate(BANDS):
            values = np.array([layer["bands"][band][key] for layer in layers], dtype=float)
            ax.bar(positions + (index - 1) * 0.25, 100 * values, width=0.23, label=band)
        ax.set(xticks=positions, xticklabels=[layer["scale"] for layer in layers], title=title, ylabel="%")
    axes[0, 0].legend()
    axes[1, 2].axis("off")
    fig.savefig(output_dir / "scale_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    report = analyze(parse_args())
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "lfp_statistics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_csv(output_dir / "lfp_statistics.csv", report["layers"])
    save_plots(output_dir, report["layers"])
    print(f"Analyzed {report['images']} images. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
