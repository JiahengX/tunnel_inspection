"""Bounded, read-only YOLO26 val diagnostics. Run from the repository root."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xyxy2xywh

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo_detector.scripts import eval_conf_sweep as sweep
from yolo_detector.scripts.final_experiments import DUAL_R2, FINAL, R2, checkpoint
from yolo_detector.yolo.diagnostic_features import (
    capture,
    feature_rows,
    samplers,
    sampling_rows,
    suppress_head,
    render_shared,
)
from yolo_detector.yolo.diagnostic_stats import gradient_rows, parameters, schedule
from yolo_detector.yolo.diagnostic_regions import masks_for, stratify
from yolo_detector.dataset_config import SOURCE_DATA_DIR
from yolo_detector.yolo.evaluator import _read_ground_truth
from yolo_detector.yolo.final_metrics import operating
from yolo_detector.yolo.model_loader import load_yolo

ALIASES = dict(
    baseline="baseline",
    p2="p2_mapped",
    lfp="p2_mapped_lfp",
    snake="p2_mapped_lfp_snake_sfs_p2_only_residual",
    mixed44="p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual",
    mixed62=FINAL,
    r2=R2,
    dual=DUAL_R2,
)
TASKS = ("errors", "features", "sampling", "parameters", "gradients")
COLORS = dict(GT=(255, 180, 0), TP=(60, 230, 60), FP=(20, 30, 255), FN=(0, 170, 255))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Aliases or experiment stems")
    parser.add_argument("--checkpoint", nargs=2, action="append", default=[], metavar=("LABEL", "PATH"))
    parser.add_argument("--mask-dir", type=Path, help="Directory of original LabelMe JSON annotations")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--queries", type=int, default=3, help="Maximum per class and spatial zone")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["errors", "features"])
    parser.add_argument("--data", type=Path, default=sweep.AUGMENTED_DATA_YAML)
    parser.add_argument("--runs", type=Path, default=sweep.DEFAULT_MODELS_ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/yolo/analysis/diagnostics"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="0 for all remaining validation images")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--visual-limit", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.15)
    args = parser.parse_args(argv)
    args.models = [ALIASES.get(n, n) for n in (args.models or ([] if args.checkpoint else ["mixed62", "r2"]))]
    for label, _ in args.checkpoint:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
            parser.error("Use alphanumeric checkpoint labels with underscores or hyphens")
        args.models.append(label)
    if len(set(args.models)) != len(args.models):
        parser.error("Duplicate experiment")
    if (
        args.batch < 1
        or args.seed < 0
        or args.queries < 1
        or args.imgsz < 32
        or args.imgsz % 32
        or not 0.001 <= args.conf < 1
        or min(args.limit, args.offset, args.visual_limit) < 0
    ):
        parser.error("Invalid batch, size, confidence or image limits")
    for k in ("runs", "data", "output"):
        setattr(args, k, sweep.resolve_path(getattr(args, k)))
    if args.mask_dir:
        args.mask_dir = sweep.resolve_path(args.mask_dir)
    elif args.data == sweep.resolve_path(sweep.AUGMENTED_DATA_YAML):
        args.mask_dir = sweep.resolve_path(SOURCE_DATA_DIR)
    return args


def frame(path, size, index):
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(path)
    h, w = image.shape[:2]
    ratio = size / max(h, w)
    rw, rh = round(w * ratio), round(h * ratio)
    x, y = (size - rw) // 2, (size - rh) // 2
    label = sweep._label_path(path)
    if not label.exists():
        raise FileNotFoundError(f"Missing label for {path}. Use an empty label file for background.")
    boxes = _read_ground_truth(label, w, h)
    gt = np.array([[b.class_id, *b.xyxy] for b in boxes], dtype=np.float32).reshape(-1, 5)
    if not np.isfinite(gt).all() or not np.isin(gt[:, 0], [0, 1, 2]).all():
        raise ValueError(f"Invalid labels in {label}")
    gt[:, 1:] = np.clip(gt[:, 1:] * ratio + [x, y, x, y], [x, y, x, y], [x + rw, y + rh, x + rw, y + rh])
    return dict(
        image=LetterBox((size, size), auto=False)(image=image),
        gt=gt,
        index=index,
        path=str(path),
        original_shape=(h, w),
        valid=(x, y, x + rw, y + rh),
    )


def make_batch(frames, device):
    images = np.stack([f["image"] for f in frames])
    x = torch.from_numpy(images[..., ::-1].copy()).permute(0, 3, 1, 2).to(device).float() / 255
    gt = torch.from_numpy(np.concatenate([f["gt"] for f in frames])).to(device)
    indices = [i for i, f in enumerate(frames) for _ in f["gt"]]
    return x, dict(
        batch_idx=torch.tensor(indices, device=device),
        cls=gt[:, 0],
        bboxes=xyxy2xywh(gt[:, 1:]) / x.shape[-1],
    )


@torch.no_grad()
def predict(model, x, frames):
    predictions = non_max_suppression(model(x)[0], 0.001, 0.5, end2end=True)
    results = []
    for f, pred in zip(frames, predictions, strict=True):
        pred = pred.cpu()
        gt = torch.from_numpy(f["gt"])
        iou = box_iou(gt[:, 1:], pred[:, :4])
        wh = gt[:, 3:5] - gt[:, 1:3]
        det = sweep.ImageDetections.from_record(
            dict(
                scores=pred[:, 4],
                classes=pred[:, 5],
                gt_classes=gt[:, 0],
                gt_sizes=wh.prod(1).sqrt(),
                iou=iou,
            ),
            0.5,
        )
        results.append((det, pred.numpy()))
    return results


def error_rows(f, det, preds, conf):
    matches = {}
    det.match(det.scores > conf, include_wrong_class=False, tp_pairs=matches)
    taken = set(matches.values())
    for g, label in enumerate(det.gt_classes):
        p = matches.get(g)
        candidates = np.where(det.classes == label, det.iou[g], 0)
        closest = p if p is not None else (int(candidates.argmax()) if candidates.any() else None)
        yield dict(
            status="TP" if p is not None else "FN",
            cls=sweep.CLASS_NAMES[label],
            gt_class=sweep.CLASS_NAMES[label],
            gt=f["gt"][g, 1:].tolist(),
            prediction=preds[closest, :4].tolist() if closest is not None else None,
            confidence=float(det.scores[closest]) if closest is not None else None,
            iou=float(det.iou[g, closest]) if closest is not None else 0.0,
            focus="small_crack_fn" if p is None and label == 0 and det.gt_sizes[g] < 32 else "",
        )
    for p in np.flatnonzero(det.scores > conf):
        if p in taken:
            continue
        ious = det.iou[:, p]
        g = int(ious.argmax()) if ious.any() else None
        yield dict(
            status="FP",
            cls=sweep.CLASS_NAMES[det.classes[p]],
            gt_class=sweep.CLASS_NAMES[det.gt_classes[g]] if g is not None else None,
            gt=f["gt"][g, 1:].tolist() if g is not None else None,
            prediction=preds[p, :4].tolist(),
            confidence=float(det.scores[p]),
            iou=float(ious[g]) if g is not None else 0.0,
            focus="water_stain_fp" if det.classes[p] == 2 else "",
        )


def panel(f, rows, title):
    image = f["image"].copy()
    if rows is None:
        rows = [dict(status="GT", gt=box[1:], cls=sweep.CLASS_NAMES[int(box[0])]) for box in f["gt"]]
    for row in rows:
        status = row["status"]
        left, t, r, b = map(round, row["gt" if status in ("GT", "FN") else "prediction"])
        label = f"{status} {row['cls']}"
        if status != "GT":
            score = row["confidence"]
            label += (" --" if score is None else f" {score:.2f}") + f" IoU={row['iou']:.2f}"
        cv2.rectangle(image, (left, t), (r, b), COLORS[status], 2)
        cv2.putText(
            image,
            label,
            (max(0, min(left, len(image) - 250)), max(16, t - 4)),
            0,
            0.48,
            COLORS[status],
            1,
            cv2.LINE_AA,
        )
    image = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(image, title, (4, 21), 0, 0.5, (255, 255, 255))
    return image


def compare_cases(paths, tables, args, out):
    grouped = defaultdict(list)
    priority = defaultdict(int)
    for row in tables["errors"]:
        grouped[row["index"], row["model"]].append(row)
        priority[row["index"]] += bool(row["focus"])
    for i in sorted(range(len(paths)), key=lambda i: -priority[i])[: args.visual_limit]:
        f = frame(paths[i], args.imgsz, i)
        panels = [panel(f, None, "GT")]
        panels += [panel(f, grouped[i, n], n) for n in args.models]
        if len(panels) % 2:
            panels.append(np.zeros_like(panels[0]))
        cv2.imwrite(
            str(out / f"comparison_{i}.jpg"),
            np.vstack([np.hstack(panels[j : j + 2]) for j in range(0, len(panels), 2)]),
        )


def diagnose(args, name, info, paths, out, tables, descriptors):
    print(name, flush=True)
    wrapper = load_yolo(info["path"])
    model = wrapper.model.eval()
    info["checkpoint_epoch"] = (wrapper.ckpt or {}).get("epoch")
    info["checkpoint_version"] = (wrapper.ckpt or {}).get("version")
    if "gradients" in args.tasks:
        policy = schedule(model, wrapper.ckpt or {}, info.get("resolved"))
        info["gradient_policy"] = policy
        tables["schedules"].append(dict(model=name, **policy))
        print("Gradient probe", name, policy, flush=True)
    del wrapper
    if tuple(model.names.values()) != sweep.CLASS_NAMES:
        raise ValueError(f"Wrong class order for {name}")
    if "parameters" in args.tasks:
        parameters(model, dict(model=name), tables)
    if not paths:
        return
    model.to(args.device)
    features, sampling = "features" in args.tasks, "sampling" in args.tasks
    records = defaultdict(list)
    for start in range(0, len(paths), args.batch):
        frames = [frame(p, args.imgsz, i) for i, p in enumerate(paths[start : start + args.batch], start)]
        if features or sampling:
            for f in frames:
                f.update(
                    mask=masks_for(f, f["original_shape"], args.mask_dir),
                    sampling=sampling,
                    seed=args.seed,
                    queries=args.queries,
                )
                if name == args.models[0]:
                    counts = np.bincount(f["mask"].ravel(), minlength=256)
                    tables["regions"].append(
                        dict(
                            index=f["index"],
                            image=f["path"],
                            background=int(counts[0]),
                            crack=int(counts[1]),
                            spalling=int(counts[2]),
                            water_stain=int(counts[3]),
                            excluded=int(counts[255]),
                        )
                    )
        x, batch = make_batch(frames, args.device)
        if features or sampling or "errors" in args.tasks:
            with capture(model, frames) if features or sampling else nullcontext() as observed:
                base = predict(model, x, frames)
            for b, (f, (det, pred)) in enumerate(zip(frames, base)):
                index = f["index"]
                tag = dict(model=name, index=index, image=f["path"])
                records["original", -1].append(det)
                if "errors" in args.tasks:
                    tables["errors"].extend(dict(**tag, **r) for r in error_rows(f, det, pred, args.conf))
                if observed:
                    maps, points = observed
                    directory = out / name / str(index) if index < args.visual_limit else None
                    if directory:
                        directory.mkdir(parents=True, exist_ok=True)
                    sampling_rows(f, maps, points, b, tag, tables, directory, sampling)
                    feature_rows(f, maps, b, tag, tables, directory, descriptors[index], features)
            if observed:
                maps.clear()
        if sampling:
            for key, module in samplers(model).items():
                for head in range(module.n_heads):
                    with suppress_head(module, head):
                        records[key, head].extend(d for d, _ in predict(model, x, frames))
        if "gradients" in args.tasks:
            details = defaultdict(list)
            gradient_rows(
                model, x, batch, dict(model=name, batch_start=start, images=len(frames)), details, policy
            )
            tables["loss"].extend(details.pop("loss"))
            for key, rows in details.items():
                if not rows:
                    continue
                with (out / f"{key}.csv").open("a", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    if not stream.tell():
                        writer.writeheader()
                    writer.writerows(rows)
                tables[key + "_summary"].extend(
                    row
                    for row in rows
                    if row["component"] == "combined" and row.get("group", "total") == "total"
                )
    for (key, head), images in records.items():
        rows, _, sizes = operating(images, args.conf)
        for row in rows:
            tables["performance"].append(dict(model=name, layer=key, removed_head=head, **row))
        small = next(s for s in sizes if s["class"] == "Crack" and s["size"] == "small")
        tables["focus"].append(
            dict(
                model=name,
                layer=key,
                removed_head=head,
                small_crack_gt=small["gt_count"],
                small_crack_fn=small["fn_count"],
                water_stain_fp=rows[2]["fp"],
            )
        )


def comparison(tables, names):
    """Compare matched stages across checkpoints. Never impute an absent value."""
    if len(names) < 2:
        return
    for table, stage, metrics in (
        ("parameters", "module", ("weight_norm",)),
        ("features", "layer", ("crack", "spalling", "water_stain", "background", "ratio")),
        ("gradients_summary", "module", ("norm", "relative_norm", "rms")),
    ):
        groups = defaultdict(list)
        for row in tables.get(table, []):
            for metric in metrics:
                if row[metric] is not None:
                    groups[row[stage], metric, row["model"]].append(row[metric])
        for (key, metric, model), values in groups.items():
            ref = groups.get((key, metric, names[0]))
            if model == names[0] or not ref:
                continue
            tables["checkpoint_comparison"].append(
                dict(
                    reference=names[0],
                    model=model,
                    table=table,
                    stage=key,
                    metric=metric,
                    reference_n=len(ref),
                    n=len(values),
                    reference_mean=float(np.mean(ref)),
                    mean=float(np.mean(values)),
                    delta=float(np.mean(values) - np.mean(ref)),
                )
            )


def export(out, args, tables, paths):
    import matplotlib.pyplot as plt

    lines = [
        "# YOLO26 validation diagnostics",
        "",
        f"{len(paths)} images · {args.imgsz}px · score > {args.conf:g} · match IoU ≥ 0.5",
        "",
        "Tasks: " + ", ".join(args.tasks),
        "",
    ]
    for name in args.models:
        hist = [r for r in tables.get("router", []) if r["model"] == name]
        if hist:
            fig, axis = plt.subplots(layout="constrained")
            for branch in ("snake", "spiral"):
                counts = np.sum([r["histogram"] for r in hist if r["branch"] == branch], axis=0)
                axis.stairs(counts, np.linspace(0, 1, 21), label=branch)
            axis.set(xlabel="Router probability", ylabel="Valid cells")
            axis.legend()
            fig.savefig(out / f"{name}_router.png")
            plt.close(fig)
        lines.extend([f"## {name}", ""])
        for policy in tables.get("schedules", []):
            if policy["model"] == name:
                lines.append(
                    f"Validation gradients only. Epoch {policy['epoch']}, {policy['status']} "
                    f"({policy['reason'] or 'native schedule'}), o2m={policy['o2m']:.5f}, o2o={policy['o2o']:.5f}."
                )
        if hist:
            lines.append(f"![Router distribution]({name}_router.png)")
        focus = [r for r in tables.get("focus", []) if r["model"] == name]
        if focus:
            first = focus[0]
            lines.append(
                f"Small Crack misses {first['small_crack_fn']}/{first['small_crack_gt']}, "
                f"Water stain FP {first['water_stain_fp']}."
            )
        scores = [r for r in tables.get("performance", []) if r["model"] == name and r["group"] == "micro"]
        if scores:
            lines.append(f"Micro recall {scores[0]['recall']:.4f}, F2 {scores[0]['f2']:.4f}.")
            if len(scores) > 1:
                worst = min(scores[1:], key=lambda r: r["f2"])
                lines.append(
                    f"Lowest leave-one-head-out F2 {worst['f2']:.4f} "
                    f"({worst['layer']} head {worst['removed_head']})."
                )
            elif "sampling" in args.tasks:
                lines.append("No SFS in this model.")
        for table, metric in (
            ("parameters", "weight_norm"),
            ("gradients_summary", "rms"),
            ("residual", "contribution"),
            ("cka", "cka"),
            ("features", "ratio"),
            ("gradient_cosine_summary", "cosine"),
        ):
            rows = [
                r
                for r in tables.get(table, [])
                if r["model"] == name and r[metric] is not None and r.get("group", "total") == "total"
            ]
            if not rows:
                continue
            lines.append(
                f"- {table} {metric} median {np.median([r[metric] for r in rows]):.5g} "
                f"({len(rows)} observations)"
            )
            if table in ("parameters", "gradients_summary"):
                modules = defaultdict(list)
                for row in rows:
                    modules[row["module"]].append(row[metric])
                fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
                ax.bar(list(modules), [np.mean(v) for v in modules.values()])
                ax.tick_params(axis="x", labelrotation=90)
                ax.set_ylabel(metric)
                image = f"{name}_{table}.png"
                fig.savefig(out / image)
                plt.close(fig)
                lines.append(f"![{table}]({image})")
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "LabelMe masks exclude overlaps and padding. Energy heatmaps use individual and shared scales. "
            "CKA uses corresponding valid cells on a pooled 16×16 grid per image. Undefined values are blank.",
            "FP IoU uses the nearest GT of any class. FN confidence and IoU refer to the best overlapping "
            "same-class candidate above the candidate floor, including rejected or duplicate matches.",
            "Gradients are recomputed on validation images in eval mode. No historical training gradients are inferred. Class BCE includes negatives by logit channel. "
            "Box/DFL gradients follow the assigned foreground class. Absent classes may have negative-only BCE.",
            "Head ablation zeros routed channels before output projection. Differences are descriptive for this subset.",
            "",
            "## Files",
            "",
        ]
    )
    for key in ("gradients", "gradient_cosine"):
        if (out / f"{key}.csv").exists():
            lines.append(f"- [{key} details]({key}.csv)")
    for key, rows in tables.items():
        if rows:
            sweep.write_csv(rows, out / f"{key}.csv", tuple(rows[0]))
            lines.append(f"- [{key}]({key}.csv) ({len(rows)} rows)")
    for image in sorted(out.glob("comparison*.jpg")):
        lines.append(f"\n![{image.stem}]({image.name})")
    for folder in sorted(out.glob("*/*/")):
        if folder.is_dir():
            lines.append(f"- [Feature maps and sampling plots]({folder.relative_to(out)}/)")
    sweep.write_json(out / "results.json", tables)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    paths = []
    strata = {}
    if set(args.tasks) != {"parameters"}:
        paths, names = sweep._dataset_split(args.data, "val")
        if args.stratified:
            paths, strata = stratify(paths, args.imgsz, args.seed)
        paths = paths[args.offset :][: args.limit or None]
        if not paths or names != dict(enumerate(sweep.CLASS_NAMES)):
            raise ValueError("Expected nonempty val selection with project class order")
    explicit = {label: sweep.resolve_path(Path(path)) for label, path in args.checkpoint}
    info = {}
    for name in args.models:
        if name not in explicit:
            info[name] = checkpoint(args, name, 0)
            continue
        path = explicit[name]
        snapshot = path.parent.parent / "experiment.resolved.yaml"
        info[name] = dict(
            path=str(path),
            sha256=sweep.sha256(path),
            resolved=sweep.load_yaml(snapshot) if path.parent.name == "weights" and snapshot.exists() else {},
        )
    args.output.mkdir(exist_ok=True, parents=True)
    out = Path(tempfile.mkdtemp(prefix="val-", dir=args.output))
    settings = dict(
        args=vars(args),
        models=info,
        split="val",
        paths=paths,
        strata=[strata.get(p) for p in paths],
        match_iou=0.5,
        candidate_floor=0.001,
    )
    sweep.write_json(out / "settings.json", json.loads(json.dumps(settings, default=str)))
    tables, descriptors = defaultdict(list), defaultdict(dict)
    for name in args.models:
        diagnose(args, name, info[name], paths, out, tables, descriptors)
    render_shared(out, tables)
    comparison(tables, args.models)
    sweep.write_json(out / "settings.json", json.loads(json.dumps(settings, default=str)))
    if "errors" in args.tasks:
        compare_cases(paths, tables, args, out)
    export(out, args, tables, paths)
    print(out)
    return out


if __name__ == "__main__":
    main()
