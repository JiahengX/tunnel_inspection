"""Bounded, read-only YOLO26 val diagnostics. Run from the repository root."""

from __future__ import annotations

import argparse
import json
import math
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
from yolo_detector.scripts.final_experiments import FINAL, R2, checkpoint
from yolo_detector.yolo.diagnostic_features import (
    capture,
    feature_rows,
    samplers,
    sampling_rows,
    suppress_head,
)
from yolo_detector.yolo.diagnostic_stats import gradient_rows, parameters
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
)
TASKS = ("errors", "features", "sampling", "parameters", "gradients")
COLORS = dict(GT=(255, 180, 0), TP=(60, 230, 60), FP=(20, 30, 255), FN=(0, 170, 255))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["mixed62", "r2"], help="Aliases or experiment stems")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["errors", "features"])
    parser.add_argument("--data", type=Path, default=sweep.AUGMENTED_DATA_YAML)
    parser.add_argument("--runs", type=Path, default=sweep.DEFAULT_MODELS_ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/yolo/analysis/diagnostics"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--limit", type=int, default=8, help="0 for all remaining validation images")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--visual-limit", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.15)
    args = parser.parse_args(argv)
    args.models = [ALIASES.get(n, n) for n in args.models]
    if len(set(args.models)) != len(args.models):
        parser.error("Duplicate experiment")
    if (
        args.batch < 1
        or args.imgsz < 32
        or args.imgsz % 32
        or not 0.001 <= args.conf < 1
        or min(args.limit, args.offset, args.visual_limit) < 0
    ):
        parser.error("Invalid batch, size, confidence or image limits")
    for k in ("runs", "data", "output"):
        setattr(args, k, sweep.resolve_path(getattr(args, k)))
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
    mask = np.zeros((size, size), np.float32)
    for _, left, t, r, b in gt:
        mask[max(0, int(t)) : math.ceil(b), max(0, int(left)) : math.ceil(r)] = 1
    return dict(
        image=LetterBox((size, size), auto=False)(image=image),
        gt=gt,
        index=index,
        path=str(path),
        foreground=mask,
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
    model = load_yolo(info["path"]).model.eval()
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
            gradient_rows(model, x, batch, dict(model=name, batch_start=start, images=len(frames)), tables)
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
            ("gradients", "rms"),
            ("residual", "contribution"),
            ("cka", "cka"),
            ("features", "ratio"),
            ("gradient_cosine", "cosine"),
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
            if table in ("parameters", "gradients"):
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
            "GT boxes approximate foreground. Heatmaps show channel mean square, individually normalized. "
            "CKA uses corresponding valid cells on a pooled 16×16 grid per image. Undefined values are blank.",
            "FP IoU uses the nearest GT of any class. FN confidence and IoU refer to the best overlapping "
            "same-class candidate above the candidate floor, including rejected or duplicate matches.",
            "Gradients use the native initial E2E loss in eval mode. Class BCE includes negatives by logit channel. "
            "Box/DFL gradients follow the assigned foreground class. Absent classes may have negative-only BCE.",
            "Head ablation zeros routed channels before output projection. Differences are descriptive for this subset.",
            "",
            "## Files",
            "",
        ]
    )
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
    if set(args.tasks) != {"parameters"}:
        paths, names = sweep._dataset_split(args.data, "val")
        paths = paths[args.offset :][: args.limit or None]
        if not paths or names != dict(enumerate(sweep.CLASS_NAMES)):
            raise ValueError("Expected nonempty val selection with project class order")
    info = {name: checkpoint(args, name, 0) for name in args.models}
    args.output.mkdir(exist_ok=True, parents=True)
    out = Path(tempfile.mkdtemp(prefix="val-", dir=args.output))
    settings = dict(
        args=vars(args), models=info, split="val", paths=paths, match_iou=0.5, candidate_floor=0.001
    )
    sweep.write_json(out / "settings.json", json.loads(json.dumps(settings, default=str)))
    tables, descriptors = defaultdict(list), defaultdict(dict)
    for name in args.models:
        diagnose(args, name, info[name], paths, out, tables, descriptors)
    if "errors" in args.tasks:
        compare_cases(paths, tables, args, out)
    export(out, args, tables, paths)
    print(out)
    return out


if __name__ == "__main__":
    main()
