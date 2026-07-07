#!/usr/bin/env python3
"""Analyze SAM evaluation results by 9 class-size subgroups."""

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
    parser = argparse.ArgumentParser(description="Analyze SAM outputs by 9 class-size subgroups.")
    parser.add_argument("--point_csv", type=Path, default=Path("outputs/eval/point/results.csv"))
    parser.add_argument("--box_csv", type=Path, default=Path("outputs/eval/box/results.csv"))
    parser.add_argument("--point_badcase_csv", type=Path, default=Path("outputs/eval/point/badcases.csv"))
    parser.add_argument("--box_badcase_csv", type=Path, default=Path("outputs/eval/box/badcases.csv"))
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def subgroup_order() -> list[str]:
    return [f"{size}_{class_name}" for class_name in DEFECT_LABELS for size in SIZE_BUCKETS]


def empty_results(prompt_type: str) -> pd.DataFrame:
    df = pd.DataFrame(columns=REQUIRED_COLUMNS)
    return coerce_results(df, prompt_type)


def coerce_results(df: pd.DataFrame, prompt_type: str) -> pd.DataFrame:
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    for column in METRIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["class_name"] = df["class_name"].astype("string")
    df["prompt_type"] = prompt_type
    return df.loc[:, REQUIRED_COLUMNS].copy()


def load_results(csv_path: Path, prompt_type: str) -> pd.DataFrame:
    if not csv_path.exists():
        warnings.warn(f"Missing CSV file: {csv_path}", stacklevel=2)
        return empty_results(prompt_type)
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        warnings.warn(f"Empty CSV file: {csv_path}", stacklevel=2)
        return empty_results(prompt_type)
    return coerce_results(df, prompt_type)


def compute_area_thresholds(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    thresholds: dict[str, tuple[float, float]] = {}
    for class_name in DEFECT_LABELS:
        areas = df.loc[df["class_name"] == class_name, "area"].dropna()
        if areas.empty:
            thresholds[class_name] = (float("nan"), float("nan"))
            continue
        thresholds[class_name] = (float(areas.quantile(1 / 3)), float(areas.quantile(2 / 3)))
    return thresholds


def size_from_area(area: float, q1: float, q2: float) -> str:
    if pd.isna(area):
        return "unknown"
    if pd.isna(q1) or pd.isna(q2):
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
    sizes: list[str] = []
    subgroups: list[str] = []
    for _, row in df.iterrows():
        class_name = str(row["class_name"])
        q1, q2 = thresholds.get(class_name, (float("nan"), float("nan")))
        size = size_from_area(float(row["area"]) if pd.notna(row["area"]) else float("nan"), q1, q2)
        sizes.append(size)
        subgroups.append(f"{size}_{class_name}" if size != "unknown" else f"unknown_{class_name}")
    df["size_bucket"] = sizes
    df["subgroup"] = subgroups
    return df


def mean_or_na(series: pd.Series) -> float:
    value = series.mean()
    return float(value) if pd.notna(value) else float("nan")


def compute_overall_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for prompt_name, df in (("Point", point_df), ("Box", box_df)):
        rows.append(
            {
                "Prompt": prompt_name,
                "Mean IoU": mean_or_na(df["iou"]),
                "Mean Dice": mean_or_na(df["dice"]),
                "Mean Score": mean_or_na(df["sam_score"]),
                "Count": int(len(df)),
            }
        )
    return pd.DataFrame(rows)


def subgroup_summary(df: pd.DataFrame, prompt_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            {
                "subgroup": subgroup_order(),
                f"{prompt_name} IoU": [float("nan")] * len(subgroup_order()),
                f"{prompt_name} Dice": [float("nan")] * len(subgroup_order()),
                f"{prompt_name} Count": [0] * len(subgroup_order()),
            }
        )
    return (
        df.groupby("subgroup", dropna=False)
        .agg(
            **{
                f"{prompt_name} IoU": ("iou", "mean"),
                f"{prompt_name} Dice": ("dice", "mean"),
                f"{prompt_name} Score": ("sam_score", "mean"),
                f"{prompt_name} Count": ("subgroup", "size"),
            }
        )
        .reset_index()
    )


def compute_subgroup_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    base = pd.DataFrame({"subgroup": subgroup_order()})
    point_metrics = subgroup_summary(point_df, "Point")
    box_metrics = subgroup_summary(box_df, "Box")
    merged = base.merge(point_metrics, on="subgroup", how="left").merge(box_metrics, on="subgroup", how="left")
    merged["Count"] = merged[["Point Count", "Box Count"]].max(axis=1).fillna(0).astype(int)
    merged = merged.rename(columns={"subgroup": "Subgroup"})
    return merged[
        [
            "Subgroup",
            "Point IoU",
            "Box IoU",
            "Point Dice",
            "Box Dice",
            "Point Score",
            "Box Score",
            "Count",
        ]
    ].copy()


def compute_size_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([point_df, box_df], ignore_index=True)
    if combined.empty:
        return pd.DataFrame(columns=["Prompt", "Size", "Mean IoU", "Mean Dice", "Count"])
    grouped = (
        combined.groupby(["prompt_type", "size_bucket"], observed=False)
        .agg(
            **{
                "Mean IoU": ("iou", "mean"),
                "Mean Dice": ("dice", "mean"),
                "Count": ("iou", "size"),
            }
        )
        .reset_index()
    )
    grouped["Prompt"] = grouped["prompt_type"].map({"point": "Point", "box": "Box"})
    grouped["Size"] = pd.Categorical(grouped["size_bucket"], categories=list(SIZE_BUCKETS), ordered=True)
    grouped = grouped.sort_values(["Prompt", "Size"])
    return grouped[["Prompt", "Size", "Mean IoU", "Mean Dice", "Count"]].copy()


def compute_one_badcase_stats(results_df: pd.DataFrame, badcase_df: pd.DataFrame, prompt_key: str) -> pd.DataFrame:
    total_by_group = results_df.groupby("subgroup").size()
    badcase_total = len(badcase_df)
    rows = []
    for subgroup in subgroup_order():
        group_badcases = badcase_df[badcase_df["subgroup"] == subgroup]
        badcase_count = int(len(group_badcases))
        group_total = int(total_by_group.get(subgroup, 0))
        rows.append(
            {
                "Subgroup": subgroup,
                f"{prompt_key}_badcase_count": badcase_count,
                f"{prompt_key}_badcase_share": badcase_count / badcase_total if badcase_total else 0.0,
                f"{prompt_key}_failure_rate": badcase_count / group_total if group_total else 0.0,
                f"{prompt_key}_mean_badcase_iou": mean_or_na(group_badcases["iou"]),
                f"{prompt_key}_mean_badcase_dice": mean_or_na(group_badcases["dice"]),
            }
        )
    return pd.DataFrame(rows)


def compute_badcase_stats(
    point_df: pd.DataFrame,
    box_df: pd.DataFrame,
    point_badcase_df: pd.DataFrame,
    box_badcase_df: pd.DataFrame,
) -> pd.DataFrame:
    point_stats = compute_one_badcase_stats(point_df, point_badcase_df, "point")
    box_stats = compute_one_badcase_stats(box_df, box_badcase_df, "box")
    return point_stats.merge(box_stats, on="Subgroup", how="outer")


def save_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def set_plot_style() -> None:
    if plt is None:
        return
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


def plot_overall(overall: pd.DataFrame, output_path: Path) -> None:
    if overall.empty or plt is None:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    overall.set_index("Prompt")[["Mean IoU", "Mean Dice"]].plot(kind="bar", ax=ax, rot=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Overall Metrics")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_subgroup_iou(subgroup_metrics: pd.DataFrame, output_path: Path) -> None:
    if subgroup_metrics.empty or plt is None:
        return
    fig, ax = plt.subplots(figsize=(12, 5.2))
    subgroup_metrics.set_index("Subgroup")[["Point IoU", "Box IoU"]].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean IoU")
    ax.set_title("9-Subgroup IoU")
    ax.legend(frameon=False)
    fig.autofmt_xdate(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_badcase_distribution(badcase_stats: pd.DataFrame, output_path: Path) -> None:
    if badcase_stats.empty or plt is None:
        return
    fig, ax = plt.subplots(figsize=(12, 5.2))
    badcase_stats.set_index("Subgroup")[["point_badcase_count", "box_badcase_count"]].plot(kind="bar", ax=ax)
    ax.set_ylabel("Badcase count")
    ax.set_title("9-Subgroup Badcase Distribution")
    ax.legend(frameon=False)
    fig.autofmt_xdate(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_size_iou(size_metrics: pd.DataFrame, output_path: Path) -> None:
    if size_metrics.empty or plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4.4))
    plot_df = size_metrics.pivot(index="Size", columns="Prompt", values="Mean IoU").reindex(list(SIZE_BUCKETS))
    plot_df.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean IoU")
    ax.set_title("Size-Bucket IoU")
    ax.legend(frameon=False)
    fig.autofmt_xdate(rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def format_thresholds(thresholds: dict[str, tuple[float, float]], prompt_name: str) -> pd.DataFrame:
    rows = []
    for class_name in DEFECT_LABELS:
        q1, q2 = thresholds[class_name]
        rows.append({"Prompt": prompt_name, "Class": class_name, "small_max_area": q1, "medium_max_area": q2})
    return pd.DataFrame(rows)


def print_section(title: str, content: pd.DataFrame) -> None:
    print(f"\n## {title}")
    if content.empty:
        print("(empty)")
    else:
        print(content.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    point_df = load_results(args.point_csv, "point")
    box_df = load_results(args.box_csv, "box")
    point_thresholds = compute_area_thresholds(point_df)
    box_thresholds = compute_area_thresholds(box_df)
    point_df = add_subgroups(point_df, point_thresholds)
    box_df = add_subgroups(box_df, box_thresholds)

    point_badcase_df = add_subgroups(load_results(args.point_badcase_csv, "point"), point_thresholds)
    box_badcase_df = add_subgroups(load_results(args.box_badcase_csv, "box"), box_thresholds)

    overall = compute_overall_metrics(point_df, box_df)
    subgroup_metrics = compute_subgroup_metrics(point_df, box_df)
    size_metrics = compute_size_metrics(point_df, box_df)
    badcase_stats = compute_badcase_stats(point_df, box_df, point_badcase_df, box_badcase_df)
    thresholds = pd.concat(
        [
            format_thresholds(point_thresholds, "Point"),
            format_thresholds(box_thresholds, "Box"),
        ],
        ignore_index=True,
    )

    save_table(overall, args.output_dir / "overall_metrics.csv")
    save_table(subgroup_metrics, args.output_dir / "subgroup_metrics.csv")
    save_table(size_metrics, args.output_dir / "size_metrics.csv")
    save_table(badcase_stats, args.output_dir / "badcase_stats.csv")
    save_table(thresholds, args.output_dir / "area_thresholds.csv")

    plot_overall(overall, args.output_dir / "overall_prompt_comparison.png")
    plot_subgroup_iou(subgroup_metrics, args.output_dir / "subgroup_iou_comparison.png")
    plot_size_iou(size_metrics, args.output_dir / "size_iou_analysis.png")
    plot_badcase_distribution(badcase_stats, args.output_dir / "badcase_distribution.png")

    print_section("Overall Metrics", overall)
    print_section("9-Subgroup Metrics", subgroup_metrics)
    print_section("Size Metrics", size_metrics)
    print_section("Badcase Distribution & Severity", badcase_stats)
    print_section("Area Thresholds", thresholds)


if __name__ == "__main__":
    main()
