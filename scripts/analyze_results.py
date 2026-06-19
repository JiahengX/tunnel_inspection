#!/usr/bin/env python3
"""Analyze SAM1 point/box baseline results for tunnel defect segmentation."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
import pandas as pd


matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFECT_LABELS = ("Crack", "Spalling", "Water stain")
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
PROMPT_ORDER = ("point", "box")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze SAM1 baseline evaluation outputs.")
    parser.add_argument(
        "--point_csv",
        type=Path,
        default=Path("outputs/original_sam1_eval/sam1_val_point/results.csv"),
    )
    parser.add_argument(
        "--box_csv",
        type=Path,
        default=Path("outputs/original_sam1_eval/sam1_val_box/results.csv"),
    )
    parser.add_argument(
        "--point_badcase_csv",
        type=Path,
        default=Path("outputs/original_sam1_eval/sam1_val_point/badcases.csv"),
    )
    parser.add_argument(
        "--box_badcase_csv",
        type=Path,
        default=Path("outputs/original_sam1_eval/sam1_val_box/badcases.csv"),
    )
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/analysis/original_sam1"))
    return parser.parse_args()


def empty_results(prompt_type: str) -> pd.DataFrame:
    df = pd.DataFrame(columns=REQUIRED_COLUMNS)
    df["prompt_type"] = pd.Series(dtype="object")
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

    if df.empty:
        warnings.warn(f"CSV has no rows: {csv_path}", stacklevel=2)
    return coerce_results(df, prompt_type)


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


def class_summary(df: pd.DataFrame, prompt_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            {
                "class_name": list(DEFECT_LABELS),
                f"{prompt_name} IoU": [float("nan")] * len(DEFECT_LABELS),
                f"{prompt_name} Dice": [float("nan")] * len(DEFECT_LABELS),
                f"{prompt_name} Count": [0] * len(DEFECT_LABELS),
            }
        )

    grouped = (
        df.groupby("class_name", dropna=False)
        .agg(
            **{
                f"{prompt_name} IoU": ("iou", "mean"),
                f"{prompt_name} Dice": ("dice", "mean"),
                f"{prompt_name} Count": ("class_name", "size"),
            }
        )
        .reset_index()
    )
    return grouped


def compute_class_metrics(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    base = pd.DataFrame({"class_name": list(DEFECT_LABELS)})
    point_metrics = class_summary(point_df, "Point")
    box_metrics = class_summary(box_df, "Box")
    merged = base.merge(point_metrics, on="class_name", how="left").merge(
        box_metrics, on="class_name", how="left"
    )
    merged["Count"] = merged[["Point Count", "Box Count"]].max(axis=1).fillna(0).astype(int)
    output = merged.rename(columns={"class_name": "Class"})
    return output[
        ["Class", "Point IoU", "Box IoU", "Point Dice", "Box Dice", "Count"]
    ].copy()


def best_worst_class(class_metrics: pd.DataFrame, prompt_name: str) -> tuple[str | None, str | None]:
    metric_col = f"{prompt_name} IoU"
    valid = class_metrics.dropna(subset=[metric_col])
    if valid.empty:
        return None, None
    best = valid.loc[valid[metric_col].idxmax(), "Class"]
    worst = valid.loc[valid[metric_col].idxmin(), "Class"]
    return str(best), str(worst)


def compute_one_badcase_stats(
    results_df: pd.DataFrame,
    badcase_df: pd.DataFrame,
    prompt_key: str,
) -> pd.DataFrame:
    total_by_class = results_df.groupby("class_name").size()
    badcase_total = len(badcase_df)

    rows = []
    for class_name in DEFECT_LABELS:
        class_badcases = badcase_df[badcase_df["class_name"] == class_name]
        badcase_count = int(len(class_badcases))
        class_total = int(total_by_class.get(class_name, 0))
        rows.append(
            {
                "Class": class_name,
                f"{prompt_key}_badcase_count": badcase_count,
                f"{prompt_key}_badcase_share": (
                    badcase_count / badcase_total if badcase_total else 0.0
                ),
                f"{prompt_key}_failure_rate": (
                    badcase_count / class_total if class_total else 0.0
                ),
                f"{prompt_key}_mean_badcase_iou": mean_or_na(class_badcases["iou"]),
                f"{prompt_key}_mean_badcase_dice": mean_or_na(class_badcases["dice"]),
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
    return point_stats.merge(box_stats, on="Class", how="outer")


def area_bucket_labels(series: pd.Series) -> pd.Series:
    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(pd.NA, index=series.index, dtype="object")

    q1 = non_null.quantile(1 / 3)
    q2 = non_null.quantile(2 / 3)
    if q1 == q2:
        return pd.Series("medium", index=series.index, dtype="object")

    return pd.cut(
        series,
        bins=[float("-inf"), q1, q2, float("inf")],
        labels=["small", "medium", "large"],
        include_lowest=True,
    ).astype("object")


def compute_area_analysis(point_df: pd.DataFrame, box_df: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([point_df, box_df], ignore_index=True)
    if combined.empty:
        return pd.DataFrame(columns=["Prompt", "Area Bucket", "Mean IoU", "Mean Dice", "Count"])

    combined = combined.copy()
    combined["area_bucket"] = area_bucket_labels(combined["area"])
    grouped = (
        combined.dropna(subset=["area_bucket"])
        .groupby(["prompt_type", "area_bucket"], observed=False)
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
    grouped["Area Bucket"] = pd.Categorical(
        grouped["area_bucket"],
        categories=["small", "medium", "large"],
        ordered=True,
    )
    grouped = grouped.sort_values(["Prompt", "Area Bucket"])
    return grouped[["Prompt", "Area Bucket", "Mean IoU", "Mean Dice", "Count"]].copy()


def save_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


def plot_overall_comparison(overall: pd.DataFrame, output_path: Path) -> None:
    if overall.empty:
        return

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    plot_df = overall.set_index("Prompt")[["Mean IoU", "Mean Dice"]]
    plot_df.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"], rot=0)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Overall Prompt Comparison")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_class_comparison(class_metrics: pd.DataFrame, output_path: Path) -> None:
    if class_metrics.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 4.6))
    plot_df = class_metrics.set_index("Class")[["Point IoU", "Box IoU"]]
    plot_df.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"])
    ax.set_ylabel("Mean IoU")
    ax.set_ylim(0, 1)
    ax.set_title("Class-Level IoU Comparison")
    ax.legend(frameon=False)
    fig.autofmt_xdate(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_badcase_distribution(badcase_stats: pd.DataFrame, output_path: Path) -> None:
    if badcase_stats.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 4.6))
    plot_df = badcase_stats.set_index("Class")[["point_badcase_count", "box_badcase_count"]]
    plot_df.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"])
    ax.set_ylabel("Badcase count")
    ax.set_title("Badcase Distribution")
    ax.legend(frameon=False)
    fig.autofmt_xdate(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_area_iou_analysis(area_metrics: pd.DataFrame, output_path: Path) -> None:
    if area_metrics.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4.4))
    plot_df = area_metrics.pivot(index="Area Bucket", columns="Prompt", values="Mean IoU")
    plot_df = plot_df.reindex(["small", "medium", "large"])
    plot_df.plot(kind="bar", ax=ax, color=["#F58518", "#4C78A8"])
    ax.set_ylabel("Mean IoU")
    ax.set_ylim(0, 1)
    ax.set_title("Area Bucket IoU Analysis")
    ax.legend(frameon=False)
    fig.autofmt_xdate(rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def prompt_comparison_summary(overall: pd.DataFrame) -> list[str]:
    if overall.empty or len(overall) < 2:
        return ["Prompt comparison is unavailable because one or more result files are empty."]

    point = overall[overall["Prompt"] == "Point"].iloc[0]
    box = overall[overall["Prompt"] == "Box"].iloc[0]
    iou_gain = box["Mean IoU"] - point["Mean IoU"]
    dice_gain = box["Mean Dice"] - point["Mean Dice"]
    score_gain = box["Mean Score"] - point["Mean Score"]

    if pd.isna(iou_gain):
        lead = "Prompt comparison is unavailable because IoU values are missing."
    elif iou_gain > 0:
        lead = "Box prompt outperforms point prompt on average IoU."
    elif iou_gain < 0:
        lead = "Point prompt outperforms box prompt on average IoU."
    else:
        lead = "Point and box prompts have the same average IoU."

    return [
        lead,
        (
            "Box - Point improvement: "
            f"IoU {iou_gain:+.4f}, Dice {dice_gain:+.4f}, SAM score {score_gain:+.4f}."
        ),
    ]


def generate_summary(
    overall: pd.DataFrame,
    class_metrics: pd.DataFrame,
    badcase_stats: pd.DataFrame,
    area_metrics: pd.DataFrame,
) -> list[str]:
    lines = prompt_comparison_summary(overall)

    for prompt_name in ("Point", "Box"):
        best, worst = best_worst_class(class_metrics, prompt_name)
        if best and worst:
            lines.append(f"{prompt_name} prompt best class is {best}; hardest class is {worst}.")

    average_iou = class_metrics[["Point IoU", "Box IoU"]].mean(axis=1, skipna=True)
    if not average_iou.dropna().empty:
        hardest_idx = average_iou.idxmin()
        stable_idx = average_iou.idxmax()
        lines.append(f"{class_metrics.loc[hardest_idx, 'Class']} is the hardest class on average.")
        lines.append(
            f"{class_metrics.loc[stable_idx, 'Class']} segmentation is relatively stable."
        )

    if not area_metrics.empty:
        area_avg = area_metrics.groupby("Area Bucket", observed=False)["Mean IoU"].mean()
        if {"small", "medium", "large"}.issubset(set(area_avg.index)):
            if area_avg["small"] < min(area_avg["medium"], area_avg["large"]):
                lines.append("Small defect regions show lower IoU.")
            else:
                lines.append("Small defect regions are not the weakest area bucket by mean IoU.")

    if not badcase_stats.empty:
        point_max = badcase_stats.loc[badcase_stats["point_badcase_count"].idxmax(), "Class"]
        box_max = badcase_stats.loc[badcase_stats["box_badcase_count"].idxmax(), "Class"]
        lines.append(f"Most point-prompt badcases are from {point_max}.")
        lines.append(f"Most box-prompt badcases are from {box_max}.")

    return lines


def print_section(title: str, content: pd.DataFrame | list[str]) -> None:
    print(f"\n## {title}")
    if isinstance(content, pd.DataFrame):
        if content.empty:
            print("(empty)")
        else:
            print(content.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    else:
        for line in content:
            print(f"- {line}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    point_df = load_results(args.point_csv, "point")
    box_df = load_results(args.box_csv, "box")
    point_badcase_df = load_results(args.point_badcase_csv, "point")
    box_badcase_df = load_results(args.box_badcase_csv, "box")

    overall = compute_overall_metrics(point_df, box_df)
    class_metrics = compute_class_metrics(point_df, box_df)
    badcase_stats = compute_badcase_stats(point_df, box_df, point_badcase_df, box_badcase_df)
    area_metrics = compute_area_analysis(point_df, box_df)
    summary = generate_summary(overall, class_metrics, badcase_stats, area_metrics)

    save_table(overall, args.output_dir / "overall_metrics.csv")
    save_table(class_metrics, args.output_dir / "class_metrics.csv")
    save_table(badcase_stats, args.output_dir / "badcase_stats.csv")
    save_table(area_metrics, args.output_dir / "area_analysis.csv")

    plot_overall_comparison(overall, args.output_dir / "overall_prompt_comparison.png")
    plot_class_comparison(class_metrics, args.output_dir / "class_iou_comparison.png")
    plot_badcase_distribution(badcase_stats, args.output_dir / "badcase_distribution.png")
    plot_area_iou_analysis(area_metrics, args.output_dir / "area_iou_analysis.png")

    print_section("Overall Metrics", overall)
    print_section("Class-Level Metrics", class_metrics)
    print_section("Badcase Distribution & Severity", badcase_stats)
    print_section("Area Analysis", area_metrics)
    print_section("Summary Report", summary)


if __name__ == "__main__":
    main()
