"""Compare native validation detections across resolutions using fixed 960 GT bins."""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import ultralytics

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo_detector.scripts import eval_conf_sweep as sweep
from yolo_detector.scripts.diagnose_model import error_rows, panel
from yolo_detector.scripts.final_experiments import R2_VARIANTS, NATIVE, R2, R2_W2, checkpoint
from yolo_detector.yolo import crack_ablation as ablation
from yolo_detector.yolo.recall_sweep import SIZE_NAMES, native_ap
from yolo_detector.yolo.yolo.sfs import DynamicMixedSFS

DEFAULT_MODELS = ("baseline", "p2_mapped", "r2")
MODELS = {n: n for n in (*ablation.COMPARISON_MODELS, "p2_mapped_1536", *R2_VARIANTS)}
MODELS["r2"] = R2
SPECIAL = "H8_50.jpg"
EDGES = (32, 96)
FIXED = .15
BUDGETS = [("fp_per_image", n) for n in (1, 3, 5, 10)]


class Observation:
    """Record native geometry and actual R2 offsets without a second forward."""

    def __init__(self, mixed):
        self.mixed = mixed

    def transform_offsets(self, module, offsets):
        return offsets

    @staticmethod
    def sampler(model):
        network = getattr(getattr(model, "backend", model), "model", model)
        module, = [m for m in network.modules() if isinstance(m, DynamicMixedSFS)]
        return module

    @contextmanager
    def observe(self, model):
        if not self.mixed:
            yield
            return
        module = self.sampler(model)
        original = module.offsets_in_key_pixels

        def begin(layer, inputs):
            _, query = inputs[0]
            self.head_sizes = np.asarray(layer.head_key_sizes(inputs[0]))
            self.query = query.shape[-2:]
            self.chunks = []

        def record(query, dtype):
            offsets = self.transform_offsets(module, original(query, dtype))
            # Preserve only mean and maximum radius per Query/group, in Key pixels.
            radii = offsets.detach().float().norm(dim=-1)
            stats = []
            for group in (radii[:, :, :module.snake_heads], radii[:, :, module.snake_heads:]):
                stats.extend((group.mean((-1, -2)), group.amax((-1, -2))))
            self.chunks.append(torch.stack(stats, -1))
            return offsets

        with module.register_forward_pre_hook(begin), patch.object(module, "offsets_in_key_pixels", record):
            yield

    def fields(self, index, gt):
        h, w = gt["imgsz"]
        result = dict(shape=[h, w], original=list(gt["ori_shape"]), pad=list(gt["ratio_pad"][1]))
        if self.mixed:
            if index == 0:
                self.stats = torch.cat(self.chunks, 1)
                self.chunks.clear()
            qh, qw = self.query
            strides = np.array([w, h]) / self.head_sizes[[0, -1]]
            if np.any(strides[:, 0] != strides[:, 1]) or self.stats.shape[1] != qh * qw:
                raise ValueError("Unexpected Key scale or incomplete Query grid")
            boxes = gt["bboxes"]
            x, y = ((boxes[:, :2] + boxes[:, 2:]) / 2).unbind(-1)
            ids = (y * qh / h).long().clamp(0, qh-1) * qw + (x * qw / w).long().clamp(0, qw-1)
            scale = self.stats.new_tensor(strides[:, 0].repeat(2))
            result["radii_px"] = (self.stats[index, ids] * scale).cpu().tolist()
        return result


def resized(original, size):
    # Ultralytics BaseDataset.load_image rounds the short side up before padding.
    return np.minimum(size, np.ceil(np.asarray(original) * (size / max(original))))


def detection(record, size, reference):
    image = sweep.ImageDetections.from_record(record, .5)
    key = record["image"]
    if key not in reference:
        sizes = image.gt_sizes.copy()
        if size != 960:
            sizes *= np.sqrt(np.prod(resized(record["original"], 960) / resized(record["original"], size)))
        reference[key] = (image.gt_classes.copy(), sizes)
    classes, sizes = reference[key]
    if not np.array_equal(classes, image.gt_classes):
        raise ValueError(f"Inconsistent GT order for {key}")
    image.gt_sizes = sizes
    return image


def metrics(images, conf, *, ap=True):
    row, matrix, sizes = sweep.evaluate_threshold(images, conf, .5, EDGES, compute_ap=ap)
    counts = np.sum(matrix, axis=0)[:-1]
    for c, prefix in enumerate(sweep.CLASS_PREFIXES):
        row[f"{prefix}_tp_count"] = matrix[c][c]
        row[f"{prefix}_fp_count"] = sum(matrix[c]) - matrix[c][c]
    # Geometric background only. Wrong classes, duplicates and localization
    # errors overlapping any GT at IoU >= .1 are excluded.
    row["crack_background_fp"] = sum(int(np.count_nonzero(
        (im.classes == 0) & (im.scores > conf) & (im.iou.max(axis=0, initial=0) < .1)
    )) for im in images)
    for metric in ("precision", "recall", "f2"):
        row[f"macro_{metric}"] = row[metric]
    row["weighted_f2"] = float(np.dot(counts, [row[f"{p}_f2"] for p in sweep.CLASS_PREFIXES])
                               / max(1, counts.sum()))
    small = next(r for r in sizes if r["class"] == "Crack" and r["size"] == "small")
    row.update(small_crack_gt=small["gt_count"], small_crack_tp=small["tp_count"],
               small_crack_recall=small["recall"], small_crack_covered_count=small["covered_count"])
    # Coverage counts each GT independently (no one-to-one suppression).
    maxima = []
    for image in images:
        active = image.scores > conf
        iou = image.iou[:, active]
        same = image.gt_classes[:, None] == image.classes[active]
        maxima.append(np.stack([iou.max(axis=1, initial=0),
                                np.where(same, iou, 0).max(axis=1, initial=0)], axis=1))
    best = np.concatenate(maxima)
    labels = np.concatenate([im.gt_classes for im in images])
    small_mask = (labels == 0) & (np.concatenate([im.gt_sizes for im in images]) < EDGES[0])
    groups = {"all": best, "small_crack": best[small_mask]}
    groups.update({p: best[labels == i] for i, p in enumerate(sweep.CLASS_PREFIXES)})
    for label, values in groups.items():
        for j, kind in enumerate(("any", "same")):
            for threshold in (.1, .3, .5):
                row[f"{label}_{kind}_coverage_{threshold}"] = (
                    float((values[:, j] >= threshold).mean()) if len(values) else None)
    return row, sizes


def sampling(record, image):
    for i, (sm, sx, pm, px) in enumerate(record.get("radii_px", [])):
        size = record["gt_sizes"][i]
        box = record["gt_boxes"][i]
        short = min(box[2]-box[0], box[3]-box[1])
        for group, mean, peak in (("snake", sm, sx), ("spiral", pm, px)):
            yield dict(image=record["image"], gt_index=i, branch=group,
                       label=sweep.CLASS_NAMES[image.gt_classes[i]],
                       bucket=SIZE_NAMES[np.searchsorted(EDGES, image.gt_sizes[i], side="right")],
                       gt_size_960=float(image.gt_sizes[i]), gt_size_px=size, short_side_px=short,
                       mean_px=mean, max_px=peak, mean_over_size=mean / size if size else None,
                       max_over_short=peak / short if short else None)


def original_boxes(record, size):
    # Map native rectangular LetterBox coordinates to original image pixels.
    scale = (np.array(record["original"]) / resized(record["original"], size))[::-1]

    def unpad(boxes):
        return ((np.asarray(boxes).reshape(-1, 2) - record["pad"]) * scale).reshape(-1, 4)

    return unpad(record["gt_boxes"]), unpad(record["boxes"])


def case_rows(record, image, size):
    boxes, predictions = original_boxes(record, size)
    gt = np.column_stack((image.gt_classes, boxes))
    return list(error_rows({"gt": gt}, image, predictions, FIXED))


def size_precision(sizes, group, predicted_sizes, conf):
    """TPs use their matched GT bin. Unmatched predictions use predicted area."""
    fp = defaultdict(int)
    for image in group:
        active = image.scores > conf
        pairs = {}
        image.match(active, include_wrong_class=False, tp_pairs=pairs)
        active[list(pairs.values())] = False
        for p in np.flatnonzero(active):
            size = predicted_sizes[id(image)][p]
            fp[sweep.CLASS_NAMES[image.classes[p]], size] += 1
            fp["overall", size] += 1
    for row in sizes:
        wrong = fp[row["class"], row["size"]]
        total = row["tp_count"] + wrong
        row.update(fp_count=wrong, precision=row["tp_count"] / total if total else None)


def analyze(records, tag, reference, tables, cases, thresholds, *, crack_budgets=False):
    images = []
    predicted_sizes = {}
    special = []
    for record in records:
        path = record["image"]
        image = detection(record, tag["imgsz"], reference)
        images.append(image)
        boxes = np.asarray(record["boxes"]).reshape(-1, 4)
        sides = np.sqrt(np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1))
        sides *= np.sqrt(np.prod(resized(record["original"], 960) / resized(record["original"], tag["imgsz"])))
        predicted_sizes[id(image)] = np.asarray(SIZE_NAMES)[np.searchsorted(EDGES, sides, side="right")]
        special.append(Path(path).name.casefold() == SPECIAL.casefold())
        row, _ = metrics([image], FIXED, ap=False)
        errors = case_rows(record, image, tag["imgsz"])
        cases[path].append((tag, errors))
        tables["per_image"].append(dict(**tag, image=path, conf=FIXED,
                                        water_stain_fp=sum(e["focus"] == "water_stain_fp" for e in errors),
                                        **{k: v for k, v in row.items() if not k.startswith("map")}))
        tables["sampling"].extend({**tag, **r} for r in sampling(record, image))
    if sum(special) != 1 or len(images) < 2:
        raise ValueError(f"Expected exactly one {SPECIAL} and at least one other validation image")
    for subset, group in (("val", images), ("without_H8_50", [im for im, flag in zip(images, special) if not flag]),
                          ("only_H8_50", [images[special.index(True)]])):
        common = dict(**tag, subset=subset, images=len(group))
        ap50, ap95 = native_ap(group, [np.ones_like(im.scores, dtype=bool) for im in group])
        budgets = sweep.recall_at_budgets(group, NATIVE["conf"], BUDGETS)
        tables["budgets"].extend({**common, **b} for b in budgets)
        if crack_budgets:
            points = ablation.crack_operating_points(group, NATIVE["conf"])
            tables["crack_budgets"].extend({**common, **b} for b in points)
        for conf in thresholds:
            row, sizes = metrics(group, conf)
            size_precision(sizes, group, predicted_sizes, conf)
            # Keep sweep's threshold-truncated AP for exact legacy comparisons.
            row["sweep_map50"] = row.pop("map50")
            row["sweep_map50_95"] = row.pop("map50_95")
            result = dict(**common, conf=conf, map50=ap50, map50_95=ap95, **row)
            tables["sweep"].append(result)
            tables["size_buckets"].extend(dict(**common, conf=conf, **r) for r in sizes)
            if conf == FIXED:
                tables["summary"].append({**result, **{f"recall_fppi_{b['budget']}": b["recall"] for b in budgets}})


def sampling_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        subset = "only_H8_50" if Path(row["image"]).name.casefold() == SPECIAL.casefold() else "without_H8_50"
        for group in ("val", subset):
            grouped[row["model"], row["imgsz"], group, row["branch"], row["label"], row["bucket"]].append(row)
    for (model, size, subset, branch, label, bucket), group in grouped.items():
        means = {}
        for field in ("gt_size_px", "short_side_px", "mean_px", "max_px", "mean_over_size", "max_over_short"):
            values = [r[field] for r in group if r[field] is not None]
            means[field] = float(np.mean(values)) if values else None
        yield dict(model=model, imgsz=size, subset=subset, branch=branch, label=label,
                   bucket=bucket, gt_count=len(group), **means)


def plots(out, tables, cases, args):
    plt = sweep.plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for axis, field in zip(axes.flat, ("map50", "map50_95", "micro_f2", "macro_f2",
                                       "small_crack_recall", "recall_fppi_3")):
        for model in args.models:
            rows = [r for r in tables["summary"] if r["model"] == model and r["subset"] == "val"]
            axis.plot([r["imgsz"] for r in rows], [r[field] for r in rows], "o-", label=model)
        axis.set(title=field, xticks=args.imgsz)
        axis.grid(alpha=.3)
    axes[0, 0].legend()
    fig.savefig(out / "trends.png")
    plt.close(fig)

    sampling_models = list(dict.fromkeys(r["model"] for r in tables["sampling"]))
    for model in sampling_models:
        model_rows = [r for r in tables["sampling"] if r["model"] == model]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        for axis, field in zip(axes, ("mean_px", "mean_over_size")):
            for branch in ("snake", "spiral"):
                for label in sweep.CLASS_NAMES:
                    rows = [r for r in model_rows if r["branch"] == branch and r["label"] == label]
                    if rows:
                        means = []
                        for size in args.imgsz:
                            values = [r[field] for r in rows if r["imgsz"] == size and r[field] is not None]
                            means.append(np.mean(values) if values else None)
                        axis.plot(args.imgsz, means, "o-" if branch == "snake" else "s--",
                                  label=f"{branch} {label}")
            axis.set(title=field, xticks=args.imgsz, xlabel="Input size")
            axis.grid(alpha=.3)
        axes[0].legend()
        fig.suptitle(model)
        suffix = "" if len(sampling_models) == 1 else f"_{model}"
        fig.savefig(out / f"sampling_trends{suffix}.png")
        plt.close(fig)

    case_plots(out, cases, args.examples, len(args.imgsz), lambda tag: f"{tag['model']} {tag['imgsz']}")


def case_plots(out, cases, examples, columns, title):
    selected = [p for p in cases if Path(p).name.casefold() == SPECIAL.casefold()]
    for focus in ("small_crack_fn", "water_stain_fp"):
        def priority(path):
            counts = [sum(e["focus"] == focus for e in errors) for _, errors in cases[path]]
            return max(counts) - min(counts), max(counts)
        ranked = sorted(cases, key=priority, reverse=True)
        selected.extend([p for p in ranked if p not in selected and priority(p)[1]][:examples])
    for index, path in enumerate(selected):
        image = cv2.imread(path)
        scale = 768 / max(image.shape[:2])
        canvas = cv2.resize(image, None, fx=scale, fy=scale)
        tiles = []
        for tag, errors in cases[path]:
            rows = [dict(e, **{k: np.asarray(e[k]) * scale for k in ("gt", "prediction") if e[k] is not None})
                    for e in errors]
            tiles.append(panel({"image": canvas}, rows, title(tag)))
        n = columns
        grid = np.vstack([np.hstack(tiles[i:i+n]) for i in range(0, len(tiles), n)])
        if not cv2.imwrite(str(out / f"case_{index}_{Path(path).stem}.jpg"), grid):
            raise OSError(path)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--imgsz", "--resolutions", type=int, nargs="+", default=[960, 1280, 1536, 1920])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=Path, default=sweep.DEFAULT_MODELS_ROOT)
    parser.add_argument("--data", type=Path, default=sweep.AUGMENTED_DATA_YAML)
    parser.add_argument("--output", type=Path, default=Path("outputs/yolo/eval/resolution"))
    parser.add_argument("--examples", type=int, default=2, help="Extra comparison images per error category")
    parser.add_argument("--threshold", type=float, action="append", help="Additional sweep threshold (repeatable)")
    parser.add_argument("--run-1536", default="p2_mapped_1536", help="Actual high-resolution run directory name")
    args = parser.parse_args(argv)
    if args.batch < 1 or args.examples < 0 or any(i < 32 or i % 32 for i in args.imgsz):
        parser.error("Expected positive batch, nonnegative examples and input sizes divisible by 32")
    args.imgsz = sorted(set(args.imgsz))
    args.models = list(dict.fromkeys(args.models))
    args.thresholds = sorted({*sweep.CONFIDENCE_THRESHOLDS, FIXED, *(args.threshold or [])})
    if not all(NATIVE["conf"] <= c <= 1 for c in args.thresholds):
        parser.error("Thresholds must be in [0.001, 1]")
    for key in ("data", "runs", "output"):
        setattr(args, key, sweep.resolve_path(getattr(args, key)))
    return args


def cache_settings(data, paths):
    return dict(schema=sweep.CACHE_VERSION, resolution_schema=1, ultralytics=ultralytics.__version__,
                data=str(data), data_sha256=sweep.sha256(data), split="val",
                dataset_sha256=sweep.dataset_fingerprint(paths), predict_config=sweep.load_yaml(sweep.PREDICT_CONFIG))


def main(argv=None):
    args = parse_args(argv)
    paths, names = sweep._dataset_split(args.data, "val")
    if names != dict(enumerate(sweep.CLASS_NAMES)) or len(paths) < 2 or sum(
            p.name.casefold() == SPECIAL.casefold() for p in paths) != 1:
        raise ValueError(f"Expected three-class val containing exactly one {SPECIAL} and other images")
    models = {name: checkpoint(args, MODELS[name], 0) for name in args.models if name != "p2_mapped_1536"}
    if "p2_mapped_1536" in args.models:
        from unittest.mock import patch as config_patch
        from yolo_detector.scripts import final_experiments as final
        original_config = final.config
        def actual_config(name, seed=0):
            cfg = original_config(name, seed)
            if name == "p2_mapped_1536":
                if Path(args.run_1536).name != args.run_1536:
                    raise ValueError("Expected run directory name")
                cfg["name"] = args.run_1536
            return cfg
        with config_patch.object(final, "config", actual_config):
            models["p2_mapped_1536"] = checkpoint(args, "p2_mapped_1536", 0)
    models = {name: models[name] for name in args.models}
    base = cache_settings(args.data, paths)
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=args.output, prefix="val-"))
    settings = dict(base, thresholds=args.thresholds, match_iou=.5, size_edges_960=EDGES,
                    fixed=FIXED, budgets=BUDGETS, image_count=len(paths), runs=[])
    main_chain = set(ablation.MAIN_CHAIN).issubset(models)
    compare = set(ablation.CELLS).issubset(models)
    if main_chain or compare:
        settings.update(crack_budgets=ablation.CRACK_BUDGETS, seed=0)
    if main_chain:
        settings["main_chain"] = ablation.MAIN_CHAIN
    if compare:
        settings["interaction"] = "(r2_w2 - r2) - (p2_w2 - p2), raw units, single seed"
    tables, cases, reference = defaultdict(list), defaultdict(list), {}
    for name, info in models.items():
        for size in sorted(args.imgsz, key=lambda n: (n != 960, n)):
            native = dict(NATIVE, imgsz=size, batch=args.batch, device=args.device, max_det=300)
            cache = args.output / "prediction_cache" / str(size)
            cache.mkdir(parents=True, exist_ok=True)
            records, file, reused = sweep.load_predictions(
                Path(info["path"]), args.data, paths, cache, dict(base, native_args=native, model=name),
                native, out / "native" / f"{name}_{size}", observer=Observation(name in ("r2", R2_W2, *R2_VARIANTS)))
            tag = dict(model=name, imgsz=size)
            settings["runs"].append(dict(**tag, path=info["path"], sha256=info["sha256"], native_args=native,
                                         cache=str(file), reused=reused))
            print(name, size, "cached" if reused else "collected", file)
            analyze(records, tag, reference, tables, cases, args.thresholds, crack_budgets=main_chain or compare)
            del records
    tables["sampling_summary"] = list(sampling_summary(tables["sampling"]))
    for rows in tables.values():
        rows.sort(key=lambda r: (args.models.index(r["model"]), r["imgsz"]))
    if main_chain:
        tables["main_ablation"] = list(ablation.main_ablation(tables))
    if compare:
        tables["interactions"] = list(ablation.evaluation_contrasts(tables))
    for entries in cases.values():
        entries.sort(key=lambda e: (args.models.index(e[0]["model"]), e[0]["imgsz"]))
    for table, rows in tables.items():
        if rows:
            sweep.write_csv(rows, out / f"{table}.csv", tuple(rows[0]))
    sweep.write_json(out / "settings.json", settings)
    sweep.write_json(out / "summary.json", {k: tables[k] for k in ("summary", "sweep", "budgets", "sampling_summary", "crack_budgets", "interactions", "main_ablation")})
    plots(out, tables, cases, args)
    print("Resolution results:", out)
    return out


if __name__ == "__main__":
    main()
