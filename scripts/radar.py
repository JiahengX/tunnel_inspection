#!/usr/bin/env python3
"""Draw 9-subgroup IoU/Dice radar charts from analyze_results outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("matplotlib is required to draw radar charts.") from exc


DEFECT_LABELS = ("Crack", "Spalling", "Water stain")
SIZE_BUCKETS = ("small", "medium", "large")
RADAR_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#000000",
    "#8b0000",
    "#ff00ff",
    "#006400",
    "#ff1493",
    "#b8860b",
    "#a65628",
    "#f781bf",
    "#999999",
    "#66c2a5",
    "#fc8d62",
    "#8da0cb",
    "#e78ac3",
    "#a6d854",
    "#ffd92f",
    "#e5c494",
    "#b3b3b3",
    "#1b9e77",
    "#d95f02",
    "#7570b3",
)
RADAR_LINESTYLES = ("-", "--", "-.", ":")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot 9-subgroup radar charts for IoU and Dice.")
    parser.add_argument("--baseline_dir", type=Path, default=Path("outputs/analysis/9/eval_origin_sam1_box"))
    parser.add_argument("--compare_dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/analysis/9/radar"))
    parser.add_argument("--labels", nargs="*", default=None, help="Names for compare_dirs. Baseline label is set separately.")
    parser.add_argument("--baseline_label", default="eval_origin_sam1")
    parser.add_argument("--prompt", choices=("box", "point"), default="box")
    return parser.parse_args()


def subgroup_order() -> list[str]:
    return [f"{size}_{class_name}" for class_name in DEFECT_LABELS for size in SIZE_BUCKETS]


def display_label(subgroup: str) -> str:
    size, class_name = subgroup.split("_", 1)
    return f"{size}\n{class_name}"


def load_metric(analysis_dir: Path, prompt: str, metric: str) -> pd.Series:
    csv_path = analysis_dir / "subgroup_metrics.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing subgroup_metrics.csv: {csv_path}")

    prompt_name = "Box" if prompt == "box" else "Point"
    value_col = f"{prompt_name} {metric}"
    df = pd.read_csv(csv_path)
    if value_col not in df.columns:
        raise ValueError(f"Missing column '{value_col}' in {csv_path}")
    return df.set_index("Subgroup")[value_col].reindex(subgroup_order()).astype(float)


def plot_radar(series_by_name: dict[str, pd.Series], metric: str, output_path: Path) -> None:
    labels = subgroup_order()
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8.5, 8.5), subplot_kw={"polar": True})
    for idx, (name, values) in enumerate(series_by_name.items()):
        plot_values = values.fillna(0.0).clip(0.0, 1.0).tolist()
        plot_values += plot_values[:1]
        color = RADAR_COLORS[idx % len(RADAR_COLORS)]
        linestyle = RADAR_LINESTYLES[(idx // len(RADAR_COLORS)) % len(RADAR_LINESTYLES)]
        ax.plot(angles, plot_values, linewidth=2, label=name, color=color, linestyle=linestyle)
        ax.fill(angles, plot_values, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([display_label(label) for label in labels], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(f"9-Subgroup {metric}", pad=24)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), frameon=False)
    ax.grid(alpha=0.35)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_merged_csv(series_by_name: dict[str, pd.Series], output_path: Path) -> None:
    df = pd.DataFrame({"Subgroup": subgroup_order()})
    for name, values in series_by_name.items():
        df[name] = values.values
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    args = parse_args()
    compare_labels = args.labels or [path.name for path in args.compare_dirs]
    if len(compare_labels) != len(args.compare_dirs):
        raise ValueError("--labels count must match --compare_dirs count.")

    all_dirs = [args.baseline_dir, *args.compare_dirs]
    all_labels = [args.baseline_label, *compare_labels]

    for metric in ("IoU", "Dice"):
        series_by_name = {
            label: load_metric(analysis_dir, args.prompt, metric)
            for label, analysis_dir in zip(all_labels, all_dirs)
        }
        metric_name = metric.lower()
        plot_radar(series_by_name, metric, args.output_dir / f"radar_{args.prompt}_{metric_name}.png")
        save_merged_csv(series_by_name, args.output_dir / f"radar_{args.prompt}_{metric_name}.csv")


if __name__ == "__main__":
    main()
