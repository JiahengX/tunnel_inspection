#!/usr/bin/env python3
"""Analyze defect class composition across small, medium, and large masks."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd


matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFECT_LABELS = ("Crack", "Spalling", "Water stain")
SIZE_ORDER = ("small", "medium", "large")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze defect classes by GT mask area bucket."
    )
    parser.add_argument("--results_csv", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def load_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Results CSV not found: {path}")

    df = pd.read_csv(path)
    required = {"class_name", "area"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    df = df[df["class_name"].isin(DEFECT_LABELS)].copy()
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df = df.dropna(subset=["class_name", "area"])
    df = df[df["area"] > 0].copy()
    if df.empty:
        raise ValueError("No valid defect instances with positive area were found.")
    return df


def assign_size_buckets(df: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    output = df.copy()
    q1 = float(output["area"].quantile(1 / 3))
    q2 = float(output["area"].quantile(2 / 3))

    if q1 < q2:
        output["size_bucket"] = pd.cut(
            output["area"],
            bins=[float("-inf"), q1, q2, float("inf")],
            labels=SIZE_ORDER,
            include_lowest=True,
        )
    else:
        percentile_rank = output["area"].rank(method="first", pct=True)
        output["size_bucket"] = pd.cut(
            percentile_rank,
            bins=[0.0, 1 / 3, 2 / 3, 1.0],
            labels=SIZE_ORDER,
            include_lowest=True,
        )

    output["size_bucket"] = pd.Categorical(
        output["size_bucket"], categories=SIZE_ORDER, ordered=True
    )
    return output, q1, q2


def build_size_class_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(df["size_bucket"], df["class_name"], dropna=False)
    counts = counts.reindex(index=SIZE_ORDER, columns=DEFECT_LABELS, fill_value=0)
    counts["Total"] = counts.sum(axis=1)
    counts["Dominant Class"] = counts[list(DEFECT_LABELS)].idxmax(axis=1)
    counts.index.name = "Size Bucket"
    return counts.reset_index()


def build_class_size_profile(df: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(df["class_name"], df["size_bucket"], dropna=False)
    counts = counts.reindex(index=DEFECT_LABELS, columns=SIZE_ORDER, fill_value=0)
    totals = counts.sum(axis=1)
    area_stats = (
        df.groupby("class_name")["area"]
        .agg(["mean", "median"])
        .reindex(DEFECT_LABELS)
    )

    profile = pd.DataFrame({"Class": list(DEFECT_LABELS)})
    for size in SIZE_ORDER:
        profile[f"{size}_count"] = [int(counts.loc[label, size]) for label in DEFECT_LABELS]
        profile[f"{size}_share"] = [
            float(counts.loc[label, size] / totals.loc[label]) if totals.loc[label] else 0.0
            for label in DEFECT_LABELS
        ]
    profile["dominant_size"] = [str(counts.loc[label].idxmax()) for label in DEFECT_LABELS]
    profile["mean_area"] = [area_stats.loc[label, "mean"] for label in DEFECT_LABELS]
    profile["median_area"] = [area_stats.loc[label, "median"] for label in DEFECT_LABELS]
    return profile


def plot_size_class_distribution(counts: pd.DataFrame, output_path: Path) -> None:
    plot_df = counts.set_index("Size Bucket")[list(DEFECT_LABELS)]
    ax = plot_df.plot(
        kind="bar",
        stacked=True,
        figsize=(8, 4.8),
        color=["#4C78A8", "#F58518", "#54A24B"],
        rot=0,
    )
    ax.set_xlabel("GT mask area bucket")
    ax.set_ylabel("Instance count")
    ax.set_title("Defect Class Distribution by Size")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Class", frameon=False)
    ax.figure.tight_layout()
    ax.figure.savefig(output_path, dpi=200)
    plt.close(ax.figure)


def print_summary(
    size_counts: pd.DataFrame,
    class_profile: pd.DataFrame,
    q1: float,
    q2: float,
) -> None:
    print(f"Area thresholds: small <= {q1:.1f}, medium <= {q2:.1f}, large > {q2:.1f}")
    print("\n## Dominant Class by Size")
    for row in size_counts.itertuples(index=False):
        print(f"{row[0]}: {row[-1]}")

    print("\n## Dominant Size by Class")
    for row in class_profile.itertuples(index=False):
        print(f"{row.Class}: {row.dominant_size}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(args.results_csv)
    bucketed, q1, q2 = assign_size_buckets(results)
    size_counts = build_size_class_counts(bucketed)
    class_profile = build_class_size_profile(bucketed)

    size_counts.to_csv(args.output_dir / "size_class_counts.csv", index=False)
    class_profile.to_csv(args.output_dir / "class_size_profile.csv", index=False)
    plot_size_class_distribution(
        size_counts,
        args.output_dir / "size_class_distribution.png",
    )
    print_summary(size_counts, class_profile, q1, q2)


if __name__ == "__main__":
    main()
