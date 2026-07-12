#!/usr/bin/env python3
"""Find the best decoder version for each 9-class subgroup."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


SUBGROUPS = (
    "small_Crack",
    "medium_Crack",
    "large_Crack",
    "small_Spalling",
    "medium_Spalling",
    "large_Spalling",
    "small_Water stain",
    "medium_Water stain",
    "large_Water stain",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank decoder versions by 9 subgroup metrics.")
    parser.add_argument("--analysis_dir", type=Path, default=Path("outputs/analysis/9"))
    parser.add_argument("--output_csv", type=Path, default=Path("outputs/analysis/9/best_decoder_by_subgroup.csv"))
    parser.add_argument("--metric", choices=("iou", "dice"), default="iou")
    return parser.parse_args()


def version_key(path: Path) -> int:
    match = re.search(r"_v(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def to_float(value: str | None) -> float:
    if value in (None, "", "nan", "NaN"):
        return float("nan")
    return float(value)


def metric_column(metric: str) -> str:
    return "Box IoU" if metric == "iou" else "Box Dice"


def read_subgroup_scores(path: Path, metric: str) -> dict[str, float]:
    column = metric_column(metric)
    with path.open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        return {row["Subgroup"]: to_float(row.get(column)) for row in rows}


def collect_best(analysis_dir: Path, metric: str) -> list[dict[str, object]]:
    best: dict[str, dict[str, object]] = {}
    for decoder_dir in sorted(analysis_dir.glob("eval_decoder_v*"), key=version_key):
        metrics_path = decoder_dir / "subgroup_metrics.csv"
        if not metrics_path.exists():
            continue
        for subgroup, score in read_subgroup_scores(metrics_path, metric).items():
            if subgroup not in SUBGROUPS or math.isnan(score):
                continue
            current = best.get(subgroup)
            if current is None or score > float(current["score"]):
                best[subgroup] = {
                    "subgroup": subgroup,
                    "best_decoder": decoder_dir.name,
                    "metric": metric,
                    "score": score,
                }

    return [best[subgroup] for subgroup in SUBGROUPS if subgroup in best]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("subgroup", "best_decoder", "metric", "score"))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = collect_best(args.analysis_dir, args.metric)
    write_csv(args.output_csv, rows)
    for row in rows:
        print(f"{row['subgroup']}: {row['best_decoder']} ({row['metric']}={row['score']:.6f})")
    print(f"Saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
