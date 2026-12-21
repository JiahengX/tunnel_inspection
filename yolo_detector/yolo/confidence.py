"""Confidence and proposal diagnostics on native postprocessed detections."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from yolo_detector.dataset_config import CLASS_NAMES
from yolo_detector.yolo.final_metrics import operating
from yolo_detector.yolo.recall_sweep import SIZE_NAMES, f_score, safe_ratio, score_states

THRESHOLDS = (.001, .003, .005, .01, .03, .05, .10, .15)
FLOOR, FIXED = THRESHOLDS[0], THRESHOLDS[-1]
KS = (5, 10, 20, 50, 100, 200)
BUDGETS = (.1, .5, 1, 3, 5, 10)
GT_STATUSES = ("tp", "assignment_conflict", "low_confidence", "wrong_class", "localization", "no_overlap_ge_0.1")
MODELS = ("r2", "r2_p2_self_sampling")


def aligned(records):
    """Canonicalize image and GT order before using the reference index as GT_id."""
    by_model = []
    for items in records:
        indexed = {str(Path(r["image"]).resolve()): r for r in items}
        if len(indexed) != len(items):
            raise ValueError("Duplicate validation image")
        by_model.append(indexed)
    first, *others = by_model
    if any(first.keys() != other.keys() for other in others):
        raise ValueError("Validation manifests differ")
    for path, a in first.items():
        yield (path, a, *(_reorder(path, a, other[path]) for other in others))


def _reorder(path, a, b):
    if any(a[k] != b[k] for k in ("shape", "original", "pad")):
        raise ValueError(f"LetterBox mismatch: {path}")
    remaining = set(range(len(b["gt_classes"])))
    order = []
    for cls, box in zip(a["gt_classes"], a["gt_boxes"], strict=True):
        idx = next((j for j in sorted(remaining) if b["gt_classes"][j] == cls and
                    np.allclose(box, b["gt_boxes"][j], atol=1e-4, rtol=0)), None)
        if idx is None:
            raise ValueError(f"Unmatched GT in {path}")
        remaining.remove(idx)
        order.append(idx)
    if remaining:
        raise ValueError(f"Extra GT in {path}")
    return {**b, **{key: [b[key][j] for j in order]
                           for key in ("gt_classes", "gt_sizes", "gt_boxes", "iou")}}


def match(image, active):
    pairs = {}
    image.match(active, include_wrong_class=False, tp_pairs=pairs)
    return pairs


def bucket(size):
    return SIZE_NAMES[np.searchsorted((32, 96), size, side="right")]


def groups(label, size):
    return (("all", "all"), (label, "all"), ("all", size), (label, size))


def best(values, mask):
    ids = np.flatnonzero(mask)
    return int(ids[values[ids].argmax()]) if ids.size else None


def details(image, record, tag):
    """Separate independent candidate evidence from strict one-to-one matches."""
    at_floor = image.scores > FLOOR
    active = image.scores > FIXED
    low, high = match(image, at_floor), match(image, active)
    gt_rows, pred_rows = [], []
    for g, cls in enumerate(image.gt_classes):
        overlaps = image.iou[g]
        same = image.classes == cls
        p = best(image.scores, at_floor & same & (overlaps >= .5))
        q = best(overlaps, at_floor)
        if g in high:
            error = "tp"
        elif np.any(active & same & (overlaps >= .5)):
            error = "assignment_conflict"
        elif p is not None:
            error = "low_confidence"
        elif np.any(at_floor & (overlaps >= .5)):
            error = "wrong_class"
        elif np.any(at_floor & (overlaps >= .1)):
            error = "localization"
        else:
            error = "no_overlap_ge_0.1"
        gt_rows.append(dict(**tag, gt_id=g, label=CLASS_NAMES[cls], size=bucket(image.gt_sizes[g]),
                            box=record["gt_boxes"][g], floor_tp_id=low.get(g), fixed_tp_id=high.get(g),
                            status_015=error, best_same_id=p, best_same_conf=float(image.scores[p]) if p is not None else None,
                            best_same_iou=float(overlaps[p]) if p is not None else None,
                            max_iou_id=q, max_iou=float(overlaps[q]) if q is not None else None,
                            max_iou_class=CLASS_NAMES[image.classes[q]] if q is not None else None,
                            max_iou_conf=float(image.scores[q]) if q is not None else None))
    for threshold, pairs in ((FLOOR, low), (FIXED, high)):
        inverse = {p: g for g, p in pairs.items()}
        for p in np.flatnonzero(image.scores > threshold):
            cls = image.classes[p]
            overlaps = image.iou[:, p]
            g = inverse.get(p)
            nearest = int(overlaps.argmax()) if overlaps.size else None
            iou = float(overlaps[nearest]) if nearest is not None else 0.
            if g is not None:
                error = "tp"
            elif np.any((image.gt_classes == cls) & (overlaps >= .5)):
                error = "duplicate"
            elif iou >= .5:
                error = "wrong_class"
            elif iou >= .1:
                error = "localization"
            else:
                error = "background"
            box = record["boxes"][p]
            side = image.gt_sizes[g] if g is not None else np.sqrt(max(0, box[2]-box[0]) * max(0, box[3]-box[1]))
            pred_rows.append(dict(**tag, threshold=threshold, pred_id=int(p), label=CLASS_NAMES[cls],
                                  box=box, size=bucket(side), confidence=float(image.scores[p]),
                                  outcome="TP" if g is not None else "FP", error=error, matched_gt_id=g,
                                  matched_iou=float(overlaps[g]) if g is not None else None,
                                  max_iou=iou, nearest_gt_id=nearest))
    return gt_rows, pred_rows


def complement(images, threshold, gt_index=None):
    rows = defaultdict(lambda: np.zeros(4, dtype=int))
    exclusive = []
    for path, (a, b) in images.items():
        left, right = (match(im, im.scores > threshold) for im in (a, b))
        for g, cls in enumerate(a.gt_classes):
            if gt_index is not None:
                for name, pairs in zip(MODELS, (left, right)):
                    gt_index[path, g, name][f"tp_id_{threshold:g}"] = pairs.get(g)
            hit_a, hit_b = g in left, g in right
            side = bucket(a.gt_sizes[g])
            for key in groups(CLASS_NAMES[cls], side):
                rows[key][2 * int(not hit_a) + int(not hit_b)] += 1
            if cls == 0 and hit_a != hit_b:
                exclusive.append(dict(image_id=path, gt_id=g, size=side, threshold=threshold,
                                      winner=MODELS[int(hit_b)], r2_pred=left.get(g), self_pred=right.get(g)))
    result = []
    for (label, size), counts in rows.items():
        both, a, b, neither = map(int, counts)
        n = int(counts.sum())
        result.append(dict(threshold=threshold, label=label, size=size, gt=n, both=both, r2_only=a,
                           self_only=b, neither=neither, r2_recall=(both+a)/n, self_recall=(both+b)/n,
                           oracle_union_recall=(both+a+b)/n))
    return result, exclusive


def three_way(images, threshold, models, gt_index=None):
    """Disjoint GT patterns in R2, P2 Self, Dual order."""
    counts = defaultdict(lambda: np.zeros(8, dtype=int))
    for path, batch in images.items():
        matches = [match(im, im.scores > threshold) for im in batch]
        for g, cls in enumerate(batch[0].gt_classes):
            if gt_index is not None:
                for model, pairs in zip(models, matches, strict=True):
                    gt_index[path, g, model][f"tp_id_{threshold:g}"] = pairs.get(g)
            pattern = sum(bit for bit, pairs in zip((4, 2, 1), matches, strict=True) if g in pairs)
            for key in groups(CLASS_NAMES[cls], bucket(batch[0].gt_sizes[g])):
                counts[key][pattern] += 1
    names = ("none", "dual_only", "self_only", "self_dual", "r2_only", "r2_dual", "r2_self", "all_three")
    for (label, size), values in counts.items():
        gt = int(values.sum())
        yield dict(threshold=threshold, label=label, size=size, gt=gt, **dict(zip(names, map(int, values))),
                   oracle_union_recall=1 - int(values[0]) / gt)


def topk(image, k, within_class):
    order = np.argsort(-image.scores, kind="stable")
    order = order[image.scores[order] > FLOOR]
    keep = np.zeros(len(image.scores), dtype=bool)
    if within_class:
        for c in range(len(CLASS_NAMES)):
            keep[order[image.classes[order] == c][:k]] = True
    else:
        keep[order[:k]] = True
    covered = (image.iou[:, keep] >= .5).any(axis=1)
    return int(keep.sum()), covered, match(image, keep)


def proposals(images, tag, tables, ks=KS):
    for scope in ("global", "per_class"):
        for k in ks:
            counts = defaultdict(lambda: np.zeros(3, dtype=int))
            total = 0
            for path, image in images.items():
                n, covered, detected = topk(image, k, scope == "per_class")
                total += n
                gt = len(covered)
                tables["topk_per_image"].append(dict(**tag, image_id=path, scope=scope, k=k, proposals=n,
                    gt=gt, covered=int(covered.sum()), tp=len(detected),
                    any_coverage=float(covered.mean()) if gt else None, recall=len(detected)/gt if gt else None))
                for g, c in enumerate(image.gt_classes):
                    for group in groups(CLASS_NAMES[c], bucket(image.gt_sizes[g])):
                        counts[group] += (1, covered[g], g in detected)
            for (label, size), values in counts.items():
                gt, hits, tp = map(int, values)
                tables["topk"].append(dict(**tag, scope=scope, k=k, label=label, size=size,
                    proposals_per_image=total/len(images), gt=gt, covered=hits, tp=tp,
                    any_coverage=hits/gt, recall=tp/gt))


def class_curves(images):
    support = np.bincount(np.concatenate([im.gt_classes for im in images]), minlength=len(CLASS_NAMES))
    curves = {name: [] for name in CLASS_NAMES}
    for threshold, predicted, correct in score_states(images, FLOOR):
        for c, name in enumerate(CLASS_NAMES):
            tp, fp = int(correct[c]), int(predicted[c] - correct[c])
            rows = curves[name]
            if rows and rows[-1]["tp"] + rows[-1]["fp"] == tp + fp:
                continue
            p = safe_ratio(tp, tp+fp)
            r = safe_ratio(tp, support[c]) if support[c] else None
            rows.append(dict(label=name, threshold=threshold, tp=tp, fp=fp, gt=int(support[c]),
                             precision=p, recall=r, fppi=fp/len(images),
                             f2=f_score(p, r, 2) if r is not None else None))
    return curves


def optimum(rows, budget=None):
    metric = "f2" if budget is None else "recall"
    feasible = (r for r in rows if budget is None or r["fppi"] <= budget)
    return max(feasible, key=lambda r: (r[metric] or 0., -r["fp"], r["threshold"]))


def joint_metrics(images, thresholds):
    cuts = np.asarray(thresholds, dtype=np.float32)
    selected = [replace(im, scores=np.where(im.scores > cuts[im.classes], im.scores, 0.)) for im in images]
    return operating(selected, 0.)[0]


def distribution(rows):
    conf = np.asarray([r["confidence"] for r in rows])
    iou = np.asarray([r["max_iou"] for r in rows])

    def rank(x):
        _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
        return (count.cumsum() - (count - 1)/2)[inverse]

    quantiles = [5, 10, 25, 50, 75, 90, 95]
    result = dict(n=len(rows), mean=float(conf.mean()), median=float(np.median(conf)),
                  **{f"p{q}": float(v) for q, v in zip(quantiles, np.percentile(conf, quantiles))})
    valid = np.ptp(conf) > 0 and np.ptp(iou) > 0
    result["pearson"] = float(np.corrcoef(conf, iou)[0, 1]) if valid else None
    result["spearman"] = float(np.corrcoef(rank(conf), rank(iou))[0, 1]) if valid else None
    return result
