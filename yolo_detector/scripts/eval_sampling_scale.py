"""Factorial R2 offset ablation during native 960 validation, with true polygon masks."""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import numpy as np
import torch
import ultralytics

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo_detector.dataset_config import SOURCE_DATA_DIR
from yolo_detector.scripts import eval_conf_sweep as sweep
from yolo_detector.scripts import eval_resolution as res
from yolo_detector.scripts.analyze_mixed_router import REGIONS, labelme_regions
from yolo_detector.yolo.yolo.sfs import BranchAwareSpatialRouter

SCALES = (1., .75, .5, .25)
BRANCHES = ("snake", "spiral")
METRICS = ("small_crack_recall", "crack_recall", "spalling_recall", "water_stain_recall",
           "map50", "map50_95", "micro_f2", "macro_f2", "weighted_f2",
           "small_crack_same_coverage_0.3", "small_crack_any_coverage_0.3",
           "recall_fppi_1", "recall_fppi_3", "recall_fppi_5", "recall_fppi_10")


def scale_offsets(offsets, split, snake, spiral):
    """Scale the complete vectors in Key pixels, including both learned displacements."""
    if snake == spiral == 1:
        return offsets
    return torch.cat((offsets[:, :, :split] * snake, offsets[:, :, split:] * spiral), dim=2)


def lookup(mask, xy, pad, resized):
    """Map input pixel-edge coordinates to original pixels. -1 marks padding/outside."""
    ix, iy = np.floor((xy - pad) * np.array(mask.shape[::-1]) / resized[::-1]).astype(np.int64).T
    inside = (ix >= 0) & (iy >= 0) & (ix < mask.shape[1]) & (iy < mask.shape[0])
    labels = np.full(len(ix), -1, dtype=np.int16)
    labels[inside] = mask[iy[inside], ix[inside]]
    return labels


def hit_counts(mask, xy, label, pad, resized):
    labels = lookup(mask, xy.reshape(-1, 2), pad, resized)
    return dict(hits=int((labels == label).sum()), points=int((labels != 255).sum()),
                outside=int((labels == -1).sum()), ignored=int((labels == 255).sum()))


class ScaleObservation(res.Observation):
    def __init__(self, snake, spiral, mask_dir):
        super().__init__(True)
        self.snake, self.spiral, self.mask_dir = snake, spiral, mask_dir
        self.parts = []

    @contextmanager
    def observe(self, model):
        sampler = self.sampler(model)
        if (sampler.snake_heads, sampler.spiral_heads) != (6, 2) or not isinstance(
                sampler.router, BranchAwareSpatialRouter):
            raise ValueError("Expected the branch-aware 6S2P R2 model")

        def router(layer, inputs, gates):
            self.gates = gates.detach().flatten(2)

        with super().observe(model), sampler.router.register_forward_hook(router):
            try:
                yield
            finally:
                self.parts.clear()
                self.gates = None

    def transform_offsets(self, module, offsets):
        scaled = scale_offsets(offsets, module.snake_heads, self.snake, self.spiral)
        self.parts.append(scaled.detach())
        return scaled

    def fields(self, index, gt):
        result = super().fields(index, gt)
        annotation = self.mask_dir / (Path(gt["im_file"]).stem + ".json")
        mask = labelme_regions(annotation, tuple(result["original"]), exclude_instances=True)
        if mask is None:
            raise ValueError(f"Expected LabelMe polygons in {annotation}")
        pad, resized = result["pad"], res.resized(result["original"], 960)
        qh, qw = self.query
        h, w = result["shape"]
        y, x = np.divmod(np.arange(qh * qw), qw)
        centers = (np.column_stack((x, y)) + .5) * [w / qw, h / qh]
        labels = lookup(mask, centers, pad, resized)
        gates = self.gates[index].cpu().numpy()
        # Retain only the current batch. Transfer foreground and GT-center offsets to CPU.
        offsets = torch.cat([part[index] for part in self.parts], dim=0)
        if index + 1 == self.gates.shape[0]:
            self.parts.clear()

        def points(ids):
            selected = offsets[torch.as_tensor(ids, device=offsets.device)].cpu().numpy()
            return centers[ids, None, None, :] + selected * (np.array([w, h]) / self.head_sizes[:, None, :])

        result["regions"] = {}
        for label, region in enumerate((*REGIONS, "valid")):
            ids = np.flatnonzero((labels >= 0) & (labels != 255) if region == "valid" else labels == label)
            if not len(ids):
                continue
            values = dict(queries=len(ids), gate_sum=gates[:, ids].sum(axis=1, dtype=np.float64).tolist())
            if 1 <= label <= 3:
                xy = points(ids)
                values["counts"] = [hit_counts(mask, group, label, pad, resized)
                                    for group in (xy[:, :6], xy[:, 6:])]
            result["regions"][region] = values

        boxes = gt["bboxes"].cpu().numpy()
        cx, cy = ((boxes[:, :2] + boxes[:, 2:]) / 2).T
        ids = (cy * qh / h).astype(int).clip(0, qh-1) * qw + (cx * qw / w).astype(int).clip(0, qw-1)
        result["targets"] = []
        for i, label, xy in zip(ids, gt["cls"].int().tolist(), points(ids)):
            result["targets"].append([
                dict(gate=float(gates[j, i]), **hit_counts(mask, group, label + 1, pad, resized))
                for j, group in enumerate((xy[:6], xy[6:]))])
        return result


def rate(num, den):
    return num / den if den else None


def summarize_regions(records, tag, tables):
    groups = defaultdict(list)
    for record in records:
        path = record["image"]
        subset = "only_H8_50" if Path(path).name.casefold() == res.SPECIAL.casefold() else "without_H8_50"
        for region, values in record["regions"].items():
            for j, branch in enumerate(BRANCHES):
                counts = values["counts"][j] if "counts" in values else {}
                row = dict(**tag, image=path, region=region, branch=branch, queries=values["queries"],
                           gate_sum=values["gate_sum"][j], **{k: counts.get(k, 0)
                           for k in ("hits", "points", "outside", "ignored")})
                row.update(gate=row["gate_sum"] / row["queries"], hit_rate=rate(row["hits"], row["points"]))
                tables["regions_per_image"].append(row)
                for group in ("val", subset):
                    groups[group, region, branch].append(row)
    for (subset, region, branch), rows in groups.items():
        totals = {k: sum(r[k] for r in rows) for k in ("queries", "gate_sum", "hits", "points", "outside", "ignored")}
        tables["regions"].append(dict(**tag, subset=subset, region=region, branch=branch, **totals,
                                      gate=totals["gate_sum"] / totals["queries"],
                                      hit_rate=rate(totals["hits"], totals["points"])))


def summarize_sampling(rows, tag, tables):
    groups = defaultdict(list)
    for row in rows:
        subset = "only_H8_50" if Path(row["image"]).name.casefold() == res.SPECIAL.casefold() else "without_H8_50"
        for group in ("val", subset):
            groups[group, row["branch"], row["label"], row["bucket"]].append(row)
    for summary in res.sampling_summary(rows):
        group = groups[summary["subset"], summary["branch"], summary["label"], summary["bucket"]]
        tables["sampling_summary"].append(dict(
            summary, **tag, gate=float(np.mean([r["gate"] for r in group])),
            hit_rate=rate(sum(r["hits"] for r in group), sum(r["points"] for r in group))))


def analyze(records, tag, reference, tables, cases, thresholds):
    start = len(tables["sampling"])
    res.analyze(records, tag, reference, tables, cases, thresholds)
    sampled = tables["sampling"][start:]
    targets = {r["image"]: r["targets"] for r in records}
    for row in sampled:
        target = targets[row["image"]][row["gt_index"]][BRANCHES.index(row["branch"])]
        row.update(target, hit_rate=rate(target["hits"], target["points"]))
    summarize_sampling(sampled, tag, tables)
    summarize_regions(records, tag, tables)


def contrasts(rows, keys, metrics):
    """Changes vs (1,1) and factorial differences in differences, in native metric units."""
    index = {(tuple(r[k] for k in keys), r["snake"], r["spiral"]): r for r in rows}
    for (key, s, p), row in index.items():
        for metric in metrics:
            a, b, c, d = (index.get((key, x, y), {}).get(metric) for x, y in ((s, p), (s, 1), (1, p), (1, 1)))
            row["delta_" + metric] = None if None in (a, d) else a - d
            row["interaction_" + metric] = None if None in (a, b, c, d) else (a - b) - (c - d)


def heatmaps(out, rows, args):
    plt = sweep.plt
    for subset in dict.fromkeys(r["subset"] for r in rows):
        cells = {(r["snake"], r["spiral"]): r for r in rows if r["subset"] == subset}
        fields = (*METRICS, "interaction_small_crack_recall")
        fig, axes = plt.subplots(4, 4, figsize=(18, 16), layout="constrained")
        for ax, field in zip(axes.flat, fields):
            data = np.array([[cells[s, p][field] for p in args.spiral] for s in args.snake], dtype=float)
            interaction = field.startswith("interaction_")
            peak = max(1e-6, float(np.max(np.abs(data[np.isfinite(data)]), initial=0)))
            colors = dict(cmap="coolwarm", vmin=-peak, vmax=peak) if interaction else dict(cmap="viridis")
            plot = ax.imshow(data, **colors)
            ax.set(xticks=range(len(args.spiral)), xticklabels=args.spiral, xlabel="Spiral",
                   yticks=range(len(args.snake)), yticklabels=args.snake, ylabel="Snake", title=field)
            for (i, j), value in np.ndenumerate(data):
                ax.text(j, i, f"{value:.4f}" if np.isfinite(value) else "NA", ha="center", va="center",
                        fontsize=8, bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=1))
            if np.isfinite(data).any():
                fig.colorbar(plot, ax=ax, shrink=.7)
        fig.savefig(out / f"heatmaps_{subset}.png", dpi=130)
        plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for branch in BRANCHES:
        parser.add_argument(f"--{branch}", f"--{branch}-scales", type=float, nargs="+", default=SCALES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--threshold", type=float, action="append", help="Additional threshold, repeatable")
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--runs", type=Path, default=sweep.DEFAULT_MODELS_ROOT)
    parser.add_argument("--data", type=Path, default=sweep.AUGMENTED_DATA_YAML)
    parser.add_argument("--mask-dir", type=Path, default=SOURCE_DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("outputs/yolo/eval/sampling_scale"))
    args = parser.parse_args(argv)
    for key in BRANCHES:
        values = list(dict.fromkeys(getattr(args, key)))
        if any(not math.isfinite(v) or v <= 0 for v in values):
            parser.error("Sampling factors must be positive and finite")
        setattr(args, key, values)
    args.thresholds = sorted({*sweep.CONFIDENCE_THRESHOLDS, .001, .003, .005, res.FIXED, *(args.threshold or [])})
    if any(not .001 <= t <= 1 for t in args.thresholds) or args.batch < 1 or args.examples < 0:
        parser.error("Expected thresholds in [0.001, 1], positive batch and nonnegative examples")
    for key in ("data", "mask_dir", "runs", "output"):
        setattr(args, key, sweep.resolve_path(getattr(args, key)))
    return args


def main(argv=None):
    args = parse_args(argv)
    paths, names = sweep._dataset_split(args.data, "val")
    if names != dict(enumerate(sweep.CLASS_NAMES)) or len(paths) < 2 or sum(
            p.name.casefold() == res.SPECIAL.casefold() for p in paths) != 1:
        raise ValueError(f"Expected three-class val with one {res.SPECIAL} and other images")
    masks = [args.mask_dir / (p.stem + ".json") for p in paths]
    info = res.checkpoint(args, res.R2, 0)
    native = dict(res.NATIVE, imgsz=960, batch=args.batch, device=args.device)
    base = dict(schema=sweep.CACHE_VERSION, scale_schema=1, ultralytics=ultralytics.__version__,
                data=str(args.data), data_sha256=sweep.sha256(args.data), split="val",
                dataset_sha256=sweep.dataset_fingerprint(paths), predict_config=sweep.load_yaml(sweep.PREDICT_CONFIG),
                mask_dir=str(args.mask_dir), masks_sha256=sweep.fingerprint([(p.name, sweep.sha256(p)) for p in masks]),
                native_args=native)
    cache = args.output / "prediction_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=args.output, prefix="val-"))
    settings = dict(base, path=info["path"], sha256=info["sha256"], thresholds=args.thresholds, match_iou=.5,
                    size_edges=res.EDGES, fixed=res.FIXED, budgets=res.BUDGETS, image_count=len(paths), runs=[])
    tables, cases, reference = defaultdict(list), defaultdict(list), {}
    for i, (snake, spiral) in enumerate(product(args.snake, args.spiral)):
        tag = dict(model="r2", imgsz=960, snake=snake, spiral=spiral)
        records, file, reused = sweep.load_predictions(
            Path(info["path"]), args.data, paths, cache, dict(base, **tag), native,
            out / "native" / f"pair_{i}", observer=ScaleObservation(snake, spiral, args.mask_dir))
        settings["runs"].append(dict(**tag, cache=str(file), reused=reused))
        print(tag, "cached" if reused else "collected", file)
        analyze(records, tag, reference, tables, cases, args.thresholds)
        del records
    contrasts(tables["summary"], ("subset",), METRICS)
    contrasts(tables["regions"], ("subset", "branch", "region"), ("gate", "hit_rate"))
    contrasts(tables["sampling_summary"], ("subset", "branch", "label", "bucket"), ("gate", "hit_rate", "mean_px"))
    for table, rows in tables.items():
        if rows:
            sweep.write_csv(rows, out / f"{table}.csv", tuple(rows[0]))
    sweep.write_json(out / "settings.json", settings)
    sweep.write_json(out / "summary.json", {k: tables[k] for k in (
        "summary", "sweep", "budgets", "regions", "sampling_summary")})
    res.case_plots(out, cases, args.examples, len(args.spiral),
                   lambda t: f"Snake {t['snake']:g}   Spiral {t['spiral']:g}")
    heatmaps(out, tables["summary"], args)
    print("Sampling scale results:", out)
    return out


if __name__ == "__main__":
    main()
