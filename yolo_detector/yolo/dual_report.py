"""Shared attribution rules and tables for BN, cap and factorial runs."""
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from yolo_detector.scripts import eval_resolution as res
from yolo_detector.yolo import confidence as cf
from yolo_detector.yolo.dual_bn import Moments
from yolo_detector.yolo.final_metrics import operating

sweep = res.sweep
THRESHOLDS = sorted(set(cf.THRESHOLDS + sweep.CONFIDENCE_THRESHOLDS))
KS = (*cf.KS, 300, 500)
IOUS = (.1, .3, .4, .5, .6, .75)


def aggregate(records, stats, mode, tables):
    merged = defaultdict(Moments)
    for record in records:
        for key, state in record["moments"].items():
            merged[key].merge(*state)
    original, variance = np.array(stats["original"])
    eps = stats["eps"]
    for region in ("all", "valid"):
        summary = dict(bn=mode, region=region)
        for stage in ("input", "bn", "ln", "value"):
            p2, p3 = (merged[f"{region}/{s}/{stage}"] for s in ("P2", "P3"))
            a, b = p2.m2 / p2.n, p3.m2 / p3.n
            gap = (p2.mean - p3.mean) / np.sqrt(.5*(a+b) + eps)
            ratio = (a + eps) / (b + eps)
            summary[stage + "_mean_abs_gap"] = float(np.abs(gap).mean())
            summary[stage + "_mean_abs_log_ratio"] = float(np.abs(np.log(ratio)).mean())
            for source, moments, var in (("P2", p2, a), ("P3", p3, b)):
                summary[source + "_" + stage + "_rms"] = float(np.sqrt((moments.mean**2 + var).mean()))
                for i, mean in enumerate(moments.mean):
                    row = dict(bn=mode, region=region, source=source, stage=stage, channel=i, n=moments.n,
                               mean=mean, variance=var[i], std=np.sqrt(var[i]), rms=np.hypot(mean, np.sqrt(var[i])),
                               standardized_gap=gap[i], variance_ratio=ratio[i])
                    if stage == "input":
                        row.update(running_mean=original[i], running_var=variance[i], delta_mean=mean-original[i],
                                   delta_variance=var[i]-variance[i], z=(mean-original[i])/np.sqrt(variance[i]+eps))
                    tables["channels"].append(row)
        for stage in ("snake", "spiral", "base", "residual", "entropy", "gates"):
            m = merged[f"{region}/P2/{stage}"]
            if stage == "gates":
                for i, branch in enumerate(("snake", "spiral")):
                    summary[branch + "_mean"] = float(m.mean[i])
                    summary[branch + "_std"] = float(np.sqrt(m.m2[i] / m.n))
            elif stage == "entropy":
                summary["entropy_nats"] = float(m.mean[0])
            else:
                summary[stage + "_rms"] = float(np.sqrt((m.mean**2 + m.m2/m.n).mean()))
        summary["residual_ratio"] = summary["residual_rms"] / (summary["base_rms"] + 1e-8)
        tables["features"].append(summary)


def attribute(row, cap, threshold, tp):
    """Trace the best pair separately from existence of any surviving correct pair."""
    best = row["best_score"]
    stage = row["stages"].get(str(cap))
    if stage is None:
        stage = dict(best_anchor=best is not None, best_pair=best is not None,
                     anchor_score=best or 0., pair_score=best or 0.,
                     anchor_hits=row["correct_count"], pair_hits=row["correct_count"])
    cut = float(np.float32(threshold))
    if tp:
        status = "tp"
    elif best is None:
        status = "localization"
    elif best <= cut:
        status = "wrong_class" if row["other_score"] > cut else "low_confidence"
    elif stage["anchor_score"] <= cut:
        status = "anchor_topk"
    elif stage["pair_score"] <= cut:
        status = "pair_topk"
    else:
        status = "match_conflict"
    return dict(**stage, best_max_det=stage["best_pair"] and best > float(np.float32(cf.FLOOR)),
                best_above_conf=best is not None and best > cut,
                covered=stage["pair_score"] > cut, tp=tp, reason=status)


def quantiles(values):
    if not len(values):
        return dict(n=0, mean=None, p5=None, p25=None, p50=None, p75=None, p95=None)
    return dict(n=len(values), mean=float(np.mean(values)), **{
        f"p{q}": float(np.percentile(values, q)) for q in (5, 25, 50, 75, 95)})


def visualize(record, evidence, gt_id, path, reason):
    image = cv2.imread(record["image"])
    box = evidence["best_box"]
    gt, pred = res.original_boxes(dict(record, boxes=[box] if box else []), 960)
    for boxes, color in (([gt[gt_id]], (0, 255, 0)), (pred, (0, 128, 255))):
        for xy in boxes:
            cv2.rectangle(image, tuple(xy[:2].astype(int)), tuple(xy[2:].astype(int)), color, 2)
    text = f"{reason} GT {gt_id} rank={evidence['global_rank']} score={evidence['best_score']}"
    cv2.putText(image, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
    cv2.imwrite(str(path), image)


def case(record, image, tag, tables, out):
    key = str(tag["cap"])
    audit = record["audit"][key]
    common = dict(**tag, image=record["image"])
    counts = np.bincount(image.classes, minlength=3)
    n = len(image.classes)
    bg = image.iou.max(0, initial=0) < .1
    cracks = image.classes == 0
    bg_count = int((bg & cracks).sum())
    tables["images"].append(dict(**common, **audit, crack_background=bg_count,
        **{f"count_{c}": int(v) for c, v in enumerate(counts)},
        **{f"share_{c}": float(v/n) if n else None for c, v in enumerate(counts)}))
    for scope in ("global", "class"):
        for group, mask in (("all", slice(None)), ("background", bg[cracks])):
            tables["crack_ranks"].append(dict(**common, scope=scope, group=group,
                **quantiles(record["crack_" + scope][mask])))
    for threshold in cf.THRESHOLDS:
        pairs = cf.match(image, image.scores > threshold)
        for g, evidence in enumerate(record["evidence"]):
            trace = attribute(evidence, tag["cap"], threshold, g in pairs)
            row = dict(**common, gt=g, label=sweep.CLASS_NAMES[image.gt_classes[g]],
                       size=cf.bucket(image.gt_sizes[g]), threshold=threshold, **trace)
            row.update({k: v for k, v in evidence.items() if k != "stages"})
            if threshold == cf.FLOOR:
                if image.gt_classes[g] == 0 and row["size"] == "small" and not trace["tp"]:
                    path = out / f"{tag['model']}_{tag['bn']}_{key}_{trace['reason']}.jpg"
                    if not path.exists():
                        visualize(record, evidence, g, path, trace["reason"])
            tables["gt"].append(row)


def analyze(records, tag, tables, out):
    images, bins, special = {}, {}, set()
    for record in records:
        path = record["image"]
        image = images[path] = sweep.ImageDetections.from_record(record, .5)
        boxes = record["boxes"]
        sides = np.sqrt(np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1))
        bins[id(image)] = np.asarray(res.SIZE_NAMES)[np.searchsorted(res.EDGES, sides, side="right")]
        if Path(path).name.casefold() == res.SPECIAL.casefold():
            special.add(path)
        case(record, image, tag, tables, out)
    for subset, paths in (("val", list(images)), ("only_H8_50", sorted(special)),
                          ("without_H8_50", [p for p in images if p not in special])):
        if not paths:
            continue
        data = {p: images[p] for p in paths}
        selected = [r for r in records if r["image"] in data]
        group = list(data.values())
        common = dict(**tag, subset=subset)
        ap = res.native_ap(group, [np.ones_like(im.scores, dtype=bool) for im in group])
        budgets = sweep.recall_at_budgets(group, cf.FLOOR, [("fp_per_image", v) for v in cf.BUDGETS])
        tables["fppi"].extend({**common, **r} for r in budgets)
        cf.proposals(data, common, tables, KS)
        for cut in THRESHOLDS:
            rows, _, sizes = operating(group, cut)
            res.size_precision(sizes, group, bins, cut)
            tables["sweep"].extend(dict(**common, threshold=cut, **r) for r in rows)
            tables["sizes"].extend(dict(**common, threshold=cut, **r) for r in sizes)
            if cut in cf.THRESHOLDS:
                coverage(group, dict(**common, threshold=cut), tables)
            if cut == cf.FLOOR:
                micro = next(r for r in rows if r["group"] == "micro")
                small = next(r for r in sizes if r["class"] == "Crack" and r["size"] == "small")
        summary = dict(**common, images=len(group), map50=ap[0], map50_95=ap[1],
                       tp=micro["tp"], fp=micro["fp"], fn=micro["fn"], small_gt=small["gt_count"],
                       small_tp=small["tp_count"], small_recall=small["recall"])
        errors(selected, data, common, tables, summary)
        tables["summary"].append(summary)


def coverage(group, tag, tables):
    maxima = defaultdict(list)
    for im in group:
        active = im.scores > tag["threshold"]
        iou = im.iou[:, active]
        same = im.classes[active] == im.gt_classes[:, None]
        best = np.stack((iou.max(1, initial=0), np.where(same, iou, 0).max(1, initial=0)), 1)
        for g, c in enumerate(im.gt_classes):
            maxima["all"].append(best[g])
            maxima[sweep.CLASS_NAMES[c]].append(best[g])
            if c == 0 and im.gt_sizes[g] < 32:
                maxima["small_crack"].append(best[g])
    for label, values in maxima.items():
        for iou in IOUS:
            any_hit, same_hit = (np.asarray(values) >= iou).mean(0)
            tables["coverage"].append(dict(**tag, label=label, iou=iou, gt=len(values),
                                           any_coverage=any_hit, same_coverage=same_hit))


def errors(records, images, tag, tables, summary):
    ranks, ahead, retained = [], [], []
    counts = np.zeros(3, dtype=int)
    scores, reasons, stages = defaultdict(list), Counter(), Counter()
    for record in records:
        im = images[record["image"]]
        retained.append(len(im.scores))
        counts += np.bincount(im.classes, minlength=3)
        audit = record["audit"][str(tag["cap"])]
        stages.update({k: v for k, v in audit.items() if k.startswith("dropped")})
        _, predictions = cf.details(im, record, {})
        for p in predictions:
            if p["label"] == "Crack":
                for name in {p["outcome"], p["error"]}:
                    scores[p["threshold"], name].append(p["confidence"])
        pairs = cf.match(im, im.scores > cf.FLOOR)
        for g, e in enumerate(record["evidence"]):
            if im.gt_classes[g] == 0 and im.gt_sizes[g] < 32:
                reasons[attribute(e, tag["cap"], cf.FLOOR, g in pairs)["reason"]] += 1
                if e["global_rank"] is not None:
                    ranks.append(e["global_rank"])
                    ahead.append(e["crack_background_ahead"])
    for cut in (cf.FLOOR, cf.FIXED):
        for name in ("TP", "FP", "background", "duplicate", "wrong_class", "localization"):
            tables["crack_confidence"].append(dict(**tag, threshold=cut, kind=name, **quantiles(scores[cut, name])))
    for name, values in (("global_rank", ranks), ("crack_background_ahead", ahead)):
        tables["small_rank"].append(dict(**tag, metric=name, **quantiles(values)))
    cap = tag["cap"]
    saturated = retained.count(cap) if cap != "raw" else None
    summary.update(**{f"count_{c}": int(v) for c, v in enumerate(counts)},
                   **{f"share_{c}": float(v/counts.sum()) if counts.sum() else None for c, v in enumerate(counts)})
    summary.update(retained=sum(retained), at_cap=saturated, at_cap_fraction=saturated/len(images) if cap != "raw" else None,
                   crack_background=len(scores[cf.FLOOR, "background"]), **stages,
                   rank_median=float(np.median(ranks)) if ranks else None,
                   background_ahead_mean=float(np.mean(ahead)) if ahead else None,
                   **{f"small_{r}": reasons[r] for r in ("anchor_topk", "pair_topk", "low_confidence",
                                                        "wrong_class", "match_conflict", "localization")})
