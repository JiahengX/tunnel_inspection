"""Validation operating points and paired contrasts for R2 x Crack BCE."""
from collections import defaultdict

import numpy as np

from yolo_detector.yolo.recall_sweep import CLASS_PREFIXES, score_states

CELLS = ("p2_mapped", "r2", "p2_mapped_crack_pos_w2", "r2_crack_pos_w2")
LFP_W2 = "p2_mapped_lfp_crack_pos_w2"
MAIN_CHAIN = ("baseline", "p2_mapped", "p2_mapped_crack_pos_w2", LFP_W2, "r2_crack_pos_w2")
COMPARISON_MODELS = (*MAIN_CHAIN, "p2_mapped_lfp", "r2")
CRACK_BUDGETS = ([("crack_fppi", v) for v in (.1, .5, 1, 3, 5, 10)]
                 + [("crack_fp", v) for v in (10, 20, 50, 100)])


def crack_operating_points(images, floor, budgets=CRACK_BUDGETS):
    """Maximize Crack TP under each cap. Measure small TP at that same threshold."""
    gt = sum(int((im.gt_classes == 0).sum()) for im in images)
    small = [(im.gt_classes == 0) & (im.gt_sizes < 32) for im in images]
    small_gt = sum(int(mask.sum()) for mask in small)
    best = {}
    # Reuse the native score event sweep. Tied detections enter together.
    for conf, predicted, correct in score_states(images, floor):
        tp = int(correct[0])
        fp = int(predicted[0]) - tp
        for unit, budget in budgets:
            cost = fp / len(images) if unit == "crack_fppi" else fp
            if cost <= budget:
                key = unit, budget
                best[key] = max(best.get(key, (-1, 0, 0)), (tp, -fp, conf))
    for (unit, budget), (tp, neg_fp, conf) in best.items():
        small_tp = 0
        for im, mask in zip(images, small, strict=True):
            matched, _ = im.match(im.scores > conf, include_wrong_class=False)
            small_tp += sum(int(mask[g]) for g in matched)
        yield dict(budget_type=unit, budget=budget, conf=conf, crack_fp=-neg_fp,
                   crack_fppi=-neg_fp/len(images), crack_gt=gt, crack_tp=tp,
                   crack_recall=tp/gt if gt else None, small_crack_gt=small_gt, small_crack_tp=small_tp,
                   small_crack_recall=small_tp/small_gt if small_gt else None)


def contrasts(rows, keys, metrics):
    """Raw differences. Higher/lower describes the metric, not significance."""
    groups = defaultdict(dict)
    for row in rows:
        if row["model"] in CELLS:
            groups[tuple(row[k] for k in keys)][row["model"]] = row
    for key, group in groups.items():
        if not all(name in group for name in CELLS):
            continue
        for metric, direction in metrics.items():
            values = [group[name][metric] for name in CELLS]
            p2, r2, p2w, r2w = values
            interaction = None if None in values else (r2w-r2)-(p2w-p2)
            yield dict(zip(keys, key), metric=metric, direction=direction, **dict(zip(CELLS, values)),
                       interaction=interaction)


def sweep_metrics():
    fixed = dict.fromkeys((
        "map50", "map50_95", "micro_precision", "micro_recall", "micro_f2",
        "macro_precision", "macro_recall", "macro_f2", "tp_count",
        "small_crack_tp", "small_crack_recall", "small_crack_any_coverage_0.5",
        "small_crack_covered_count",
    ), "higher")
    fixed.update(total_fp_count="lower", fn_count="lower", crack_background_fp="lower")
    fixed["small_crack_gt"] = "descriptive"  # Shared denominator, no optimization direction.
    for cls in CLASS_PREFIXES:
        for metric in ("precision", "recall", "f1", "f2", "tp_count", "fp_count"):
            fixed[f"{cls}_{metric}"] = "lower" if metric == "fp_count" else "higher"
    return fixed


def evaluation_contrasts(tables):
    directed = {k: v for k, v in sweep_metrics().items() if v != "descriptive"}
    for table, keys, metrics in (
        ("sweep", ("conf",), directed),
        ("budgets", ("budget_type", "budget"), {"recall": "higher", "crack_recall": "higher"}),
        ("crack_budgets", ("budget_type", "budget"), {"crack_recall": "higher", "small_crack_recall": "higher"}),
    ):
        for row in contrasts(tables[table], ("imgsz", "subset", *keys), metrics):
            yield {**dict(source=table, conf=None, budget_type=None, budget=None), **row}


def main_ablation(tables):
    """Adjacent deltas at identical resolution, validation subset and confidence."""
    metrics = sweep_metrics()
    budgets = defaultdict(dict)
    for row in tables["budgets"]:
        if row["budget_type"] == "fp_per_image":
            budgets[row["model"], row["imgsz"], row["subset"]][f"recall_fppi_{row['budget']}"] = row["recall"]
    for row in tables["crack_budgets"]:
        if row["budget_type"] == "crack_fppi":
            for metric in ("crack_recall", "small_crack_recall"):
                budgets[row["model"], row["imgsz"], row["subset"]][f"{metric}_crack_fppi_{row['budget']}"] = row[metric]
    groups = defaultdict(dict)
    for row in tables["sweep"]:
        if row["model"] in MAIN_CHAIN:
            groups[row["imgsz"], row["subset"], row["conf"]][row["model"]] = row
    for (size, subset, conf), group in groups.items():
        previous = {}
        for step, model in enumerate(MAIN_CHAIN, 1):
            row = group[model]
            values = {key: row[key] for key in metrics}
            values.update(budgets[model, size, subset])
            delta = {"delta_" + k: v - previous[k] if v is not None and previous.get(k) is not None else None
                     for k, v in values.items()}
            yield dict(imgsz=size, subset=subset, conf=conf, step=step, model=model,
                       previous_model=MAIN_CHAIN[step-2] if step > 1 else None, **values, **delta)
            previous = values
