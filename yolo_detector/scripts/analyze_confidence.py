#!/usr/bin/env python3
"""Compare R2, P2 self-sampling and optional dual-source sampling on cached, postprocessed native val detections."""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics.cfg import DEFAULT_CFG_DICT

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo_detector.scripts import eval_conf_sweep as sweep
from yolo_detector.scripts import eval_resolution as res
from yolo_detector.scripts.diagnose_model import panel
from yolo_detector.scripts.final_experiments import DUAL_R2
from yolo_detector.yolo import confidence as cf
from yolo_detector.yolo.final_metrics import operating

SUBSETS = ("val", "without_H8_50", "only_H8_50")
EXCLUSIVE_FIELDS = ("image_id", "gt_id", "size", "threshold", "winner", "r2_pred", "self_pred")


def collect(args, out):
    paths, names = sweep._dataset_split(args.data, "val")
    if names != dict(enumerate(sweep.CLASS_NAMES)) or len(paths) < 2 or sum(
            p.name.casefold() == res.SPECIAL.casefold() for p in paths) != 1:
        raise ValueError(f"Expected three-class val with one {res.SPECIAL} and other images")
    base = res.cache_settings(args.data, paths)
    native = dict(res.NATIVE, imgsz=960, batch=1, device=args.device)
    max_det = base["predict_config"]["predict"].get("max_det", DEFAULT_CFG_DICT["max_det"])
    settings = dict(base, native_args=native, match_iou=.5, max_det=max_det, thresholds=cf.THRESHOLDS,
                    comparison_conf=cf.FIXED, size_edges=res.EDGES, top_k=cf.KS, class_fppi=cf.BUDGETS,
                    split_count=len(paths), subsets=SUBSETS, examples_per_model=args.examples, checkpoints={},
                    cache_dir=str(args.cache_dir), score_rule="score > threshold",
                    coordinates="native LetterBox xyxy, zero-based GT and prediction indices",
                    selection="Class F2 thresholds fitted on full val only, reused on both slices")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name in args.models:
        info = res.checkpoint(args, res.MODELS[name], 0)
        data, cache, reused = sweep.load_predictions(
            Path(info["path"]), args.data, paths, args.cache_dir, dict(base, native_args=native, model=name),
            native, out / "native" / name, observer=res.Observation(True))
        settings["checkpoints"][name] = dict(path=info["path"], sha256=info["sha256"], cache=str(cache),
            reused=reused, at_max_det=sum(len(r["scores"]) == max_det for r in data))
        records.append(data)
    return settings, records


def distributions(preds, tag, tables):
    grouped = defaultdict(list)
    for row in preds:
        for label, size in cf.groups(row["label"], row["size"]):
            for outcome in (row["outcome"], "all"):
                grouped[row["threshold"], label, size, outcome].append(row)
    for (threshold, label, size, outcome), group in grouped.items():
        tables["distributions"].append(dict(**tag, threshold=threshold, label=label, size=size,
                                            outcome=outcome, **cf.distribution(group)))


def figures(out, subset, predicted, curves):
    plt = sweep.plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    hist, grid = plt.subplots(len(curves), 3, figsize=(16, 4 * len(curves)), layout="constrained")
    scatter, dots = plt.subplots(len(curves), 3, figsize=(16, 4 * len(curves)), layout="constrained")
    bins = np.geomspace(cf.FLOOR, 1., 31)
    for j, cls in enumerate(sweep.CLASS_NAMES):
        for i, name in enumerate(curves):
            label = ("R2", "P2 Self", "Dual")[i]
            rows = curves[name][cls]
            if rows[0]["gt"]:
                axes[0, j].plot([r["recall"] for r in rows], [r["precision"] for r in rows], label=label)
                axes[1, j].plot([r["fppi"] for r in rows], [r["recall"] for r in rows], label=label)
            preds = [r for r in predicted[name] if r["threshold"] == cf.FLOOR and r["label"] == cls]
            for outcome in ("FP", "TP"):
                matches = [r for r in preds if r["outcome"] == outcome]
                dots[i, j].scatter([r["confidence"] for r in matches], [r["max_iou"] for r in matches],
                                   s=8, alpha=.5, label=outcome)
                for size in cf.SIZE_NAMES:
                    values = [r["confidence"] for r in matches if r["size"] == size]
                    if values:
                        grid[i, j].hist(values, bins=bins, histtype="step", label=f"{outcome} {size}")
            for ax, ylabel in ((dots[i, j], "Max IoU"), (grid[i, j], "Count")):
                ax.set(title=f"{label} / {cls}", xscale="log", xlim=(cf.FLOOR, 1),
                       xlabel="Confidence", ylabel=ylabel)
                ax.axvline(cf.FIXED, color="black", ls=":", lw=1)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7)
            grid[i, j].set_yscale("symlog", linthresh=1)
        axes[0, j].set(title=cls, xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
        axes[1, j].set(xlabel="Class FP per image", ylabel="Recall", ylim=(0, 1.01))
        axes[1, j].set_xscale("symlog", linthresh=.1)
        for ax in axes[:, j]:
            if ax.lines:
                ax.legend()
            ax.grid(alpha=.3)
    for graph, stem in ((fig, "pr_fppi"), (hist, "confidence"), (scatter, "iou")):
        graph.savefig(out / f"{stem}_{subset}.png", dpi=120)
        plt.close(graph)


def cases(out, exclusive, pairs, records, limit):
    """Prefer small cracks at the working point, then other distinct exclusive GTs."""
    seen, counts = set(), Counter()
    for row in sorted(exclusive, key=lambda r: (r["size"] != "small", -r["threshold"])):
        path, g, winner = row["image_id"], row["gt_id"], row["winner"]
        if (path, g, winner) in seen or counts[winner] >= limit:
            continue
        seen.add((path, g, winner))
        counts[winner] += 1
        image = cv2.imread(path)
        if image is None:
            raise OSError(path)
        tiles = []
        for im, record, p in zip(pairs[path], records[path], (row["r2_pred"], row["self_pred"], row.get("dual_pred"))):
            gt, boxes = res.original_boxes(record, 960)
            hit = p is not None
            if not hit:
                p = cf.best(im.iou[g], (im.scores > cf.FLOOR) & (im.iou[g] > 0))
            targets = [gt[g]] + ([boxes[p]] if p is not None else [])
            # Use the same crop on both sides, including the other model's candidate.
            tiles.append((im, targets, p, hit))
        coords = np.array([box for _, targets, _, _ in tiles for box in targets])
        x, y = np.maximum(0, coords[:, :2].min(0).astype(int) - 80)
        right, bottom = coords[:, 2:].max(0).astype(int) + 80
        crop = image[y:bottom, x:right]
        ratio = 800 / max(crop.shape[:2])
        canvas = cv2.resize(crop, None, fx=ratio, fy=ratio)
        rendered = []
        for name, (im, targets, p, hit) in zip(("R2", "P2 Self", "Dual"), tiles):
            gt_box = (targets[0] - [x, y, x, y]) * ratio
            annotations = [dict(status="GT", cls="Crack", gt=gt_box)]
            title = f"{name} {'TP' if hit else 'FN'} @ {row['threshold']:g}"
            if p is not None:
                score, iou = float(im.scores[p]), float(im.iou[g, p])
                title += f"  {'match' if hit else 'candidate'} {sweep.CLASS_NAMES[im.classes[p]]} {score:.4f} IoU={iou:.3f}"
                box = (targets[1] - [x, y, x, y]) * ratio
                overlay = canvas.copy()
                cv2.rectangle(overlay, tuple(np.rint(box[:2]).astype(int)), tuple(np.rint(box[2:]).astype(int)),
                              (60, 230, 60) if hit else (20, 140, 255), 4)
            else:
                title += "  no overlapping candidate"
                overlay = canvas
            overlay = cv2.copyMakeBorder(overlay, 0, 0, 0, max(0, 600-overlay.shape[1]), cv2.BORDER_CONSTANT)
            rendered.append(panel({"image": overlay}, annotations, title))
        file = out / f"exclusive_{Path(path).stem}_gt{g}_{winner}_{row['threshold']:g}.jpg"
        if not cv2.imwrite(str(file), np.hstack(rendered)):
            raise OSError(file)


def analyze(records, out, examples):
    tables = defaultdict(list)
    models = (*cf.MODELS, DUAL_R2) if len(records) == 3 else cf.MODELS
    aligned = {path: data for path, *data in cf.aligned(records)}
    pairs, predictions, thresholds = {}, defaultdict(dict), {}
    for path, data in aligned.items():
        reference = {}
        pairs[path] = tuple(res.detection(r, 960, reference) for r in data)
        for name, im, record in zip(models, pairs[path], data, strict=True):
            gt, preds = cf.details(im, record, dict(model=name, image_id=path,
                                                   is_h8_50=Path(path).name.casefold() == res.SPECIAL.casefold()))
            tables["gt"].extend(gt)
            tables["predictions"].extend(preds)
            predictions[name][path] = preds

    gt_index = {(r["image_id"], r["gt_id"], r["model"]): r for r in tables["gt"]}
    for subset in SUBSETS:
        selected = {p: pair for p, pair in pairs.items() if subset == "val" or
                    (Path(p).name.casefold() == res.SPECIAL.casefold()) == (subset == "only_H8_50")}
        original_pair = {path: batch[:2] for path, batch in selected.items()}
        for threshold in cf.THRESHOLDS:
            index = gt_index if subset == "val" else None
            rows, exclusive = cf.complement(original_pair, threshold, index)
            if len(models) == 3:
                tables["three_way"].extend(dict(subset=subset, **r)
                    for r in cf.three_way(selected, threshold, models, index))
                if index is not None:
                    exclusive = []
                    for path, batch in selected.items():
                        for g, cls in enumerate(batch[0].gt_classes):
                            ids = [index[path, g, m][f"tp_id_{threshold:g}"] for m in models]
                            hits = [p is not None for p in ids]
                            entry = dict(image_id=path, gt_id=g, threshold=threshold, size=cf.bucket(batch[0].gt_sizes[g]),
                                         r2_pred=ids[0], self_pred=ids[1], dual_pred=ids[2])
                            tables["three_way_gt"].append(dict(**entry, label=sweep.CLASS_NAMES[cls],
                                pattern="".join("Y" if hit else "N" for hit in hits)))
                            if cls == 0 and sum(hits) == 1:
                                exclusive.append(dict(**entry, winner=models[hits.index(True)]))
            tables["complementarity"].extend(dict(subset=subset, **row) for row in rows)
            if subset == "val":
                tables["exclusive_cracks"].extend(exclusive)
        curves, preds = {}, {}
        for i, name in enumerate(models):
            tag = dict(model=name, subset=subset)
            images = {path: pair[i] for path, pair in selected.items()}
            batch = list(images.values())
            preds[name] = [r for path in selected for r in predictions[name][path]]
            distributions(preds[name], tag, tables)
            groups = defaultdict(list)
            for r in tables["gt"]:
                if r["image_id"] in selected and r["model"] == name:
                    for key in cf.groups(r["label"], r["size"]):
                        groups[key].append(r)
            for (label, size), group in groups.items():
                counts = Counter(r["status_015"] for r in group)
                scores = [r["best_same_conf"] for r in group if r["best_same_conf"] is not None]
                tables["gt_errors"].append(dict(**tag, label=label, size=size, gt=len(group),
                    best_same_count=len(scores), best_same_median=float(np.median(scores)) if scores else None,
                    **{key: counts[key] for key in cf.GT_STATUSES}))
            cf.proposals(images, tag, tables)
            curves[name] = cf.class_curves(batch)
            if subset == "val":
                thresholds[name] = []
            for label, rows in curves[name].items():
                tables["curves"].extend(dict(**tag, **row) for row in rows)
                for budget in cf.BUDGETS:
                    tables["fppi"].append(dict(**tag, budget=budget, **cf.optimum(rows, budget)))
                if subset == "val":
                    best = cf.optimum(rows)
                    cut = best["threshold"] if best["gt"] else cf.FIXED
                    thresholds[name].append(cut)
                    tables["thresholds"].append(dict(**tag, **best, applied_threshold=cut))
            for policy, rows in (("fixed_015", operating(batch, cf.FIXED)[0]),
                                 ("val_class_f2", cf.joint_metrics(batch, thresholds[name]))):
                tables["joint"].extend(dict(**tag, policy=policy, **row) for row in rows)
        figures(out, subset, preds, curves)
    cases(out, tables["exclusive_cracks"], pairs, aligned, examples)
    return tables


def export(out, tables, settings):
    fields = {"exclusive_cracks": EXCLUSIVE_FIELDS,
              "predictions": ("model", "image_id", "is_h8_50", "threshold", "pred_id", "label", "box",
                              "size", "confidence", "outcome", "error", "matched_gt_id", "matched_iou",
                              "max_iou", "nearest_gt_id"),
              "distributions": ("model", "subset", "threshold", "label", "size", "outcome", "n", "mean",
                                "median", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "pearson", "spearman")}
    if "three_way" in tables:
        fields["exclusive_cracks"] = (*EXCLUSIVE_FIELDS, "dual_pred")
    for key in fields:
        tables.setdefault(key, [])
    for table, rows in tables.items():
        if rows or table in fields:
            sweep.write_csv(rows, out / f"{table}.csv", tuple(rows[0]) if rows else fields[table])
    sweep.write_json(out / "settings.json", settings)
    summary = {key: tables[key] for key in ("thresholds", "joint", "fppi", "topk", "complementarity", "distributions", "gt_errors")}
    if "three_way" in tables:
        summary["three_way"] = tables["three_way"]
    sweep.write_json(out / "summary.json", summary)
    lines = ["# R2 与 P2 Self 置信度诊断", "",
             f"val 共 {settings['split_count']} 张。原生后处理 floor=0.001，max_det={settings['max_det']}。"
             "未保留的候选不可观测。Top-K 仅衡量进入 SAM 前的候选质量。",
             "阈值只在完整 val 搜索，子集复用该阈值。各项结果均为验证集诊断。",
             "Oracle 是一对一检出集合的并集召回上限，实际融合性能仍需单独测量。",
             "", "## 小裂缝互补性", "", "|切片|阈值|GT|共同|仅 R2|仅 Self|共同漏检|Oracle Recall|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in tables["complementarity"]:
        if r["label"] == "Crack" and r["size"] == "small":
            lines.append("|{subset}|{threshold}|{gt}|{both}|{r2_only}|{self_only}|{neither}|{oracle_union_recall:.3f}|".format(**r))
    if "three_way" in tables:
        lines[0] = "# R2、P2 Self 与 Dual-Source 置信度诊断"
        lines += ["", "## 三模型小裂缝互补性（完整 val）", "",
                  "|阈值|GT|仅 Dual|三者共同|全部漏检|Oracle Recall|", "|---|---:|---:|---:|---:|---:|"]
        for r in tables["three_way"]:
            if r["subset"] == "val" and r["label"] == "Crack" and r["size"] == "small":
                lines.append("|{threshold}|{gt}|{dual_only}|{all_three}|{none}|{oracle_union_recall:.3f}|".format(**r))
    lines += ["", "## 完整 val 的分类别 F2 阈值", ""]
    for r in tables["thresholds"]:
        lines.append("- {model} / {label} 采用 {applied_threshold:.8g}，GT 数为 {gt}".format(**r))
    lines += ["", "## 联合应用阈值", "", "|模型|策略|Micro F2|Recall|FPPI|", "|---|---|---:|---:|---:|"]
    for r in tables["joint"]:
        if r["subset"] == "val" and r["group"] == "micro":
            lines.append("|{model}|{policy}|{f2:.4f}|{recall:.4f}|{fppi:.4f}|".format(**r))
    lines += ["", "## 小裂缝 GT 归因（0.15）", ""]
    for model in settings["checkpoints"]:
        counts = Counter(r["status_015"] for r in tables["gt"] if r["model"] == model
                         and r["size"] == "small" and r["label"] == "Crack")
        lines.append(f"- {model} " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    lines += ["", "## 小裂缝候选筛选（完整 val）", "",
              "|模型|策略|K|每图框数|类别无关覆盖率|同类 Recall|", "|---|---|---:|---:|---:|---:|"]
    for r in tables["topk"]:
        if r["subset"] == "val" and r["label"] == "Crack" and r["size"] == "small":
            lines.append("|{model}|{scope}|{k}|{proposals_per_image:.2f}|{any_coverage:.4f}|{recall:.4f}|".format(**r))
    lines += ["", "低置信度表示有同类 IoU≥0.5 候选但均未通过 0.15。高分框被其他 GT 占用单列为匹配冲突。",
              "关联分析使用保留框与任意 GT 的最大 IoU，无 GT 按 0 计。常量或样本不足时相关系数留空。",
              "每类 Top-K 可保留最多 3K 个框。请结合 topk.csv 的实际每图候选量比较覆盖率。"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=sweep.DEFAULT_MODELS_ROOT)
    parser.add_argument("--data", type=Path, default=sweep.AUGMENTED_DATA_YAML)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/yolo/eval/resolution/prediction_cache/960"))
    parser.add_argument("--output", type=Path, default=Path("outputs/yolo/analysis/confidence"))
    parser.add_argument("--examples", type=int, default=8, help="Maximum unique crack cases per winning model")
    parser.add_argument("--include-dual", action="store_true", help="Add the trained dual-source R2 to both controls")
    args = parser.parse_args(argv)
    args.models = (*cf.MODELS, DUAL_R2) if args.include_dual else cf.MODELS
    if args.examples < 0:
        parser.error("Expected --examples >= 0")
    for key in ("runs", "data", "cache_dir", "output"):
        setattr(args, key, sweep.resolve_path(getattr(args, key)))
    out = args.output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    settings, records = collect(args, out)
    tables = analyze(records, out, args.examples)
    export(out, tables, settings)
    print("Confidence analysis:", out)
    return out


if __name__ == "__main__":
    main()
