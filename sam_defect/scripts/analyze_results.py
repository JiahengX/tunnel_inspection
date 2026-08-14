#!/usr/bin/env python3
"""Analyze SAM evaluation results by original classes and 9 class-size subgroups."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


DEFECT_LABELS = ("Crack", "Spalling", "Water stain")
SIZE_BUCKETS = ("small", "medium", "large")
REQUIRED_COLUMNS = (
    "image_name",
    "json_name",
    "instance_id",
    "class_name",
    "prompt_type",
    "iou",
    "dice",
    "sam_score",
    "area",
    "bbox",
)
METRIC_COLUMNS = ("iou", "dice", "sam_score", "area")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze SAM evaluation outputs.")
    parser.add_argument("--point_csv", type=Path, default=Path("outputs/eval/point/results.csv"))
    parser.add_argument("--box_csv", type=Path, default=Path("outputs/eval/box/results.csv"))
    parser.add_argument("--point_badcase_csv", type=Path, default=Path("outputs/eval/point/badcases.csv"))
    parser.add_argument("--box_badcase_csv", type=Path, default=Path("outputs/eval/box/badcases.csv"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/analysis"))
    return parser.parse_args()


def subgroup_order() -> list[str]:
    return [f"{size}_{class_name}" for class_name in DEFECT_LABELS for size in SIZE_BUCKETS]


def coerce_results(df: pd.DataFrame, prompt_type: str) -> pd.DataFrame:
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    for column in METRIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["class_name"] = df["class_name"].astype("string")
    df["prompt_type"] = prompt_type
    return df.loc[:, REQUIRED_COLUMNS].copy()


def empty_results(prompt_type: str) -> pd.DataFrame:
    return coerce_results(pd.DataFrame(columns=REQUIRED_COLUMNS), prompt_type)


def load_results(csv_path: Path, prompt_type: str) -> pd.DataFrame:
    if not csv_path.exists():
        warnings.warn(f"Missing CSV file: {csv_path}", stacklevel=2)
        return empty_results(prompt_type)
    try:
        return coerce_results(pd.read_csv(csv_path), prompt_type)
    except pd.errors.EmptyDataError:
        warnings.warn(f"Empty CSV file: {csv_path}", stacklevel=2)
        return empty_results(prompt_type)


def mean_or_na(series: pd.Series) -> float:
    value = series.mean()
    return float(value) if pd.notna(value) else float("nan")


def compute_area_thresholds(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    thresholds: dict[str, tuple[float, float]] = {}
    for class_name in DEFECT_LABELS:
        areas = df.loc[df["class_name"] == class_name, "area"].dropna()
        thresholds[class_name] = (
            float(areas.quantile(1 / 3)) if not areas.empty else float("nan"),
            float(areas.quantile(2 / 3)) if not areas.empty else float("nan"),
        )
    return thresholds


def size_from_area(area: float, q1: float, q2: float) -> str:
    if pd.isna(area) or pd.isna(q1) or pd.isna(q2):
        return "unknown"
    if q1 == q2:
        return "medium"
    if area <= q1:
        return "small"
    if area <= q2:
        return "medium"
    return "large"


def add_subgroups(df: pd.DataFrame, thresholds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    df = df.copy()
    sizes, subgroups = [], []
    for _, row in df.iterrows():
        class_name = str(row["class_name"])
        q1, q2 = thresholds.get(class_name, (float("nan"), float("nan")))
        size = size_from_area(float(row["area"]) if pd.notna(row["area"]) else float("nan"), q1, q2)
        sizes.append(size)
        subgroups.append(f"{size}_{class_name}" if size != "unknown" else f"unknown_{class_name}")
    df["size_bucket"] = sizes
    df["subgroup"] = subgroups
    return df


def overall_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for prompt, df in (("Point", point_df), ("Box", box_df)):
        rows.append(
            {
                "Prompt": prompt,
                "Mean IoU": mean_or_na(df["iou"]),
                "Mean Dice": mean_or_na(df["dice"]),
                "Mean Score": mean_or_na(df["sam_score"]),
                "Count": len(df),
            }
        )
    return pd.DataFrame(rows)


def grouped_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame, group_col: str, labels: list[str]) -> pd.DataFrame:
    base = pd.DataFrame({group_col: labels})
    frames = []
    for prompt, df in (("Point", point_df), ("Box", box_df)):
        if df.empty:
            metrics = pd.DataFrame(
                {
                    group_col: labels,
                    f"{prompt} IoU": [float("nan")] * len(labels),
                    f"{prompt} Dice": [float("nan")] * len(labels),
                    f"{prompt} Score": [float("nan")] * len(labels),
                    f"{prompt} Count": [0] * len(labels),
                }
            )
        else:
            metrics = (
                df.groupby(group_col, dropna=False)
                .agg(
                    **{
                        f"{prompt} IoU": ("iou", "mean"),
                        f"{prompt} Dice": ("dice", "mean"),
                        f"{prompt} Score": ("sam_score", "mean"),
                        f"{prompt} Count": (group_col, "size"),
                    }
                )
                .reset_index()
            )
            for column in (f"{prompt} IoU", f"{prompt} Dice", f"{prompt} Score", f"{prompt} Count"):
                if column not in metrics.columns:
                    metrics[column] = 0 if column.endswith(" Count") else float("nan")
        frames.append(metrics)

    merged = base.merge(frames[0], on=group_col, how="left").merge(frames[1], on=group_col, how="left")
    merged["Count"] = merged[["Point Count", "Box Count"]].max(axis=1).fillna(0).astype(int)
    return merged


def class_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    metrics = grouped_metrics(point_df, box_df, "class_name", list(DEFECT_LABELS))
    return metrics.rename(columns={"class_name": "Class"})[
        ["Class", "Point IoU", "Box IoU", "Point Dice", "Box Dice", "Point Score", "Box Score", "Count"]
    ]


def subgroup_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    metrics = grouped_metrics(point_df, box_df, "subgroup", subgroup_order())
    return metrics.rename(columns={"subgroup": "Subgroup"})[
        ["Subgroup", "Point IoU", "Box IoU", "Point Dice", "Box Dice", "Point Score", "Box Score", "Count"]
    ]


def size_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([point_df, box_df], ignore_index=True)
    if combined.empty:
        return pd.DataFrame(columns=["Prompt", "Size", "Mean IoU", "Mean Dice", "Count"])
    out = (
        combined.groupby(["prompt_type", "size_bucket"], observed=False)
        .agg(**{"Mean IoU": ("iou", "mean"), "Mean Dice": ("dice", "mean"), "Count": ("iou", "size")})
        .reset_index()
    )
    out["Prompt"] = out["prompt_type"].map({"point": "Point", "box": "Box"})
    out["Size"] = pd.Categorical(out["size_bucket"], categories=list(SIZE_BUCKETS), ordered=True)
    return out.sort_values(["Prompt", "Size"])[["Prompt", "Size", "Mean IoU", "Mean Dice", "Count"]]


def badcase_stats(
    results_df: pd.DataFrame,
    badcase_df: pd.DataFrame,
    group_col: str,
    labels: list[str],
    prompt_key: str,
) -> pd.DataFrame:
    total_by_group = results_df.groupby(group_col).size()
    badcase_total = len(badcase_df)
    rows = []
    for label in labels:
        group_badcases = badcase_df[badcase_df[group_col] == label]
        badcase_count = len(group_badcases)
        group_total = int(total_by_group.get(label, 0))
        rows.append(
            {
                group_col: label,
                f"{prompt_key}_badcase_count": badcase_count,
                f"{prompt_key}_badcase_share": badcase_count / badcase_total if badcase_total else 0.0,
                f"{prompt_key}_failure_rate": badcase_count / group_total if group_total else 0.0,
                f"{prompt_key}_mean_badcase_iou": mean_or_na(group_badcases["iou"]),
                f"{prompt_key}_mean_badcase_dice": mean_or_na(group_badcases["dice"]),
            }
        )
    return pd.DataFrame(rows)


def merged_badcase_stats(
    point_df: pd.DataFrame,
    box_df: pd.DataFrame,
    point_badcase_df: pd.DataFrame,
    box_badcase_df: pd.DataFrame,
    group_col: str,
    labels: list[str],
    output_col: str,
) -> pd.DataFrame:
    point_stats = badcase_stats(point_df, point_badcase_df, group_col, labels, "point")
    box_stats = badcase_stats(box_df, box_badcase_df, group_col, labels, "box")
    return point_stats.merge(box_stats, on=group_col, how="outer").rename(columns={group_col: output_col})


def threshold_table(point_thresholds: dict[str, tuple[float, float]], box_thresholds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    rows = []
    for prompt, thresholds in (("Point", point_thresholds), ("Box", box_thresholds)):
        for class_name in DEFECT_LABELS:
            q1, q2 = thresholds[class_name]
            rows.append({"Prompt": prompt, "Class": class_name, "small_max_area": q1, "medium_max_area": q2})
    return pd.DataFrame(rows)


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def setup_plots() -> None:
    if plt is None:
        return
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})


def plot_bars(df: pd.DataFrame, index_col: str, value_cols: list[str], path: Path, title: str, ylim: bool = False) -> None:
    if plt is None or df.empty:
        return
    fig_width = max(7.0, min(14.0, len(df) * 1.2))
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    df.set_index(index_col)[value_cols].plot(kind="bar", ax=ax)
    if ylim:
        ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.autofmt_xdate(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_section(title: str, df: pd.DataFrame) -> None:
    print(f"\n## {title}")
    if df.empty:
        print("(empty)")
    else:
        print(df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_plots()

    point_df = load_results(args.point_csv, "point")
    box_df = load_results(args.box_csv, "box")
    point_thresholds = compute_area_thresholds(point_df)
    box_thresholds = compute_area_thresholds(box_df)
    point_df = add_subgroups(point_df, point_thresholds)
    box_df = add_subgroups(box_df, box_thresholds)
    point_badcase_df = add_subgroups(load_results(args.point_badcase_csv, "point"), point_thresholds)
    box_badcase_df = add_subgroups(load_results(args.box_badcase_csv, "box"), box_thresholds)

    overall = overall_metrics(point_df, box_df)
    class_out = class_metrics(point_df, box_df)
    subgroup_out = subgroup_metrics(point_df, box_df)
    size_out = size_metrics(point_df, box_df)
    class_badcases = merged_badcase_stats(point_df, box_df, point_badcase_df, box_badcase_df, "class_name", list(DEFECT_LABELS), "Class")
    subgroup_badcases = merged_badcase_stats(point_df, box_df, point_badcase_df, box_badcase_df, "subgroup", subgroup_order(), "Subgroup")
    thresholds = threshold_table(point_thresholds, box_thresholds)

    save_table(overall, args.output_dir / "overall_metrics.csv")
    save_table(class_out, args.output_dir / "class_metrics.csv")
    save_table(class_badcases, args.output_dir / "badcase_stats.csv")
    save_table(subgroup_out, args.output_dir / "subgroup_metrics.csv")
    save_table(size_out, args.output_dir / "size_metrics.csv")
    save_table(subgroup_badcases, args.output_dir / "subgroup_badcase_stats.csv")
    save_table(thresholds, args.output_dir / "area_thresholds.csv")

    plot_bars(overall, "Prompt", ["Mean IoU", "Mean Dice"], args.output_dir / "overall_prompt_comparison.png", "Overall Metrics", True)
    plot_bars(class_out, "Class", ["Point IoU", "Box IoU"], args.output_dir / "class_iou_comparison.png", "Class-Level IoU", True)
    plot_bars(class_badcases, "Class", ["point_badcase_count", "box_badcase_count"], args.output_dir / "badcase_distribution.png", "Class Badcases")
    plot_bars(subgroup_out, "Subgroup", ["Point IoU", "Box IoU"], args.output_dir / "subgroup_iou_comparison.png", "9-Subgroup IoU", True)
    plot_bars(subgroup_badcases, "Subgroup", ["point_badcase_count", "box_badcase_count"], args.output_dir / "subgroup_badcase_distribution.png", "9-Subgroup Badcases")

    print_section("Overall Metrics", overall)
    print_section("Class-Level Metrics", class_out)
    print_section("Class Badcase Distribution & Severity", class_badcases)
    print_section("9-Subgroup Metrics", subgroup_out)
    print_section("Size Metrics", size_out)
    print_section("9-Subgroup Badcase Distribution & Severity", subgroup_badcases)
    print_section("Area Thresholds", thresholds)


if __name__ == "__main__":
    main()
