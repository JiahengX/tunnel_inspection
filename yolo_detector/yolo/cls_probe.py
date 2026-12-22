"""Training-only transforms and split-aware statistics for one feature space."""
import csv
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, pairwise_distances, precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

from yolo_detector.dataset_config import CLASS_NAMES

BG = "Background"
TASKS = (("crack_bg", BG, False), ("crack_water", CLASS_NAMES[2], False),
         ("small_crack_bg", BG, True), ("small_crack_water", CLASS_NAMES[2], True))
SUBSETS = ("train", "val", "without_H8_50", "only_H8_50")


def labels(rows, small):
    return np.array([r["label"] if (r["foreground"] and (not small or r["bucket"] == "small"))
                     or r["label"] == BG else "" for r in rows], dtype=str)


def fit(x, y, train, negative):
    mask = train & np.isin(y, [CLASS_NAMES[0], negative])
    selected = y[mask] == CLASS_NAMES[0]
    if len(np.unique(selected)) != 2:
        return None
    return LogisticRegression(class_weight="balanced", max_iter=1000).fit(x[mask], selected)


def evaluate(probe, x, y):
    out = dict(roc_auc=None, pr_auc=None, precision=None, recall=None, f1=None, status="ok")
    if probe is None:
        out["status"] = "missing_train_class"
    elif len(np.unique(y)) != 2:
        out["status"] = "missing_eval_class"
    else:
        prob = probe.predict_proba(x)[:, 1]
        p, r, _ = precision_recall_curve(y, prob)
        precision, recall, f1, _ = precision_recall_fscore_support(y, prob >= .5, average="binary", zero_division=0)
        out.update(roc_auc=roc_auc_score(y, prob), pr_auc=auc(r, p), precision=precision, recall=recall, f1=f1)
    return out


def distances(x, y, seed):
    rng = np.random.default_rng(seed)
    indices = [rng.choice(ids, min(512, len(ids)), replace=False)
               for ids in (np.flatnonzero(y), np.flatnonzero(~y))]
    a, b = map(len, indices)
    result = dict(sample_crack=a, sample_negative=b, silhouette=None)
    values = x[np.concatenate(indices)]
    for metric, suffix in (("euclidean", "distance"), ("cosine", "cosine")):
        matrix = pairwise_distances(values, metric=metric) if a+b else np.empty((0, 0))
        if metric == "cosine":
            matrix = 1 - matrix
        for group, part in (("crack", matrix[:a, :a]), ("negative", matrix[a:, a:])):
            pairs = part[np.triu_indices(len(part), 1)]
            result[group+"_"+suffix] = float(pairs.mean()) if len(pairs) else None
        result["between_"+suffix] = float(matrix[:a, a:].mean()) if a and b else None
        if metric == "euclidean" and min(a, b) >= 2:
            np.fill_diagonal(matrix, 0.)
            result["silhouette"] = silhouette_score(matrix, np.arange(a+b) < a, metric="precomputed")
    return result


def analyze(rows, arrays, tag, tables, path, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = np.array([r["split"] == "train" for r in rows], bool)
    special = np.array([Path(r["image_id"]).stem.casefold() == "h8_50" for r in rows], bool)
    subsets = dict(zip(SUBSETS, (train, ~train, ~train & ~special, ~train & special)))
    all_labels = labels(rows, False)
    fit_mask = train & (all_labels != "")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained", squeeze=False, sharex="col", sharey="col")
    fig.suptitle(" / ".join(map(str, tag.values())))
    native = np.array([r["crack_conf"] for r in rows])
    for col, (stage, raw) in enumerate(arrays.items()):
        base = dict(**tag, stage=stage, channels=raw.shape[1])
        if not fit_mask.any():
            for task, _, _ in TASKS:
                for split in SUBSETS:
                    tables["linear_probe"].append(dict(**base, task=task, split=split, status="no_train_features"))
            continue
        x = StandardScaler().fit(raw[fit_mask]).transform(raw)
        if fit_mask.sum() >= 2 and np.any(x[fit_mask].var(0) > 0):
            pca = PCA(n_components=2, svd_solver="full").fit(x[fit_mask])
            coords = pca.transform(x)
            for axis, split in zip(axes[:, col], ("train", "val")):
                axis.set_title(f"{stage} {split}")
                for group in sorted({r["group"] for r in rows}):
                    idx = np.flatnonzero(subsets[split] & np.array([r["group"] == group for r in rows]))
                    idx = np.random.default_rng(seed).choice(idx, min(800, len(idx)), replace=False)
                    axis.scatter(*coords[idx].T, label=group, s=5, alpha=.5)
                axis.legend(fontsize=6)
        for task, negative, small in TASKS:
            y = labels(rows, small)
            probe = fit(x, y, train, negative)
            for split, subset in subsets.items():
                mask = subset & np.isin(y, (CLASS_NAMES[0], negative))
                truth = y[mask] == CLASS_NAMES[0]
                common = dict(**base, task=task, split=split, crack=int(truth.sum()), negative=int((~truth).sum()))
                metrics = evaluate(probe, x[mask], truth)
                metrics.update(native_roc_auc=None, native_pr_auc=None)
                if len(np.unique(truth)) == 2:
                    p, r, _ = precision_recall_curve(truth, native[mask])
                    metrics.update(native_roc_auc=roc_auc_score(truth, native[mask]), native_pr_auc=auc(r, p))
                tables["linear_probe"].append(dict(**common, **metrics))
                tables["separability"].append(dict(**common, **distances(x[mask], truth, seed)))
        centers = {}
        masks = {label: all_labels == label for label in (*CLASS_NAMES, BG)}
        for group_name in ("small_crack", "small_water", "background", "hard_background"):
            masks[group_name] = np.array([r["group"] == group_name for r in rows], bool)
        for label, mask in masks.items():
            reference = x[train & mask]
            if len(reference):
                centers[label] = reference.mean(0)
            for split in SUBSETS[1:]:
                group = x[subsets[split] & mask]
                shift = cosine = None
                if len(group) and len(reference):
                    center = group.mean(0)
                    shift = np.linalg.norm(center - centers[label])
                    denom = np.linalg.norm(center) * np.linalg.norm(centers[label])
                    cosine = center @ centers[label] / denom if denom else None
                tables["distribution_shift"].append(dict(**base, label=label, split=split, train_n=len(reference),
                    val_n=len(group), center_distance=shift, rms_shift=shift/np.sqrt(x.shape[1]) if shift is not None else None,
                    center_cosine=cosine))
        reference_counts = {label: int((train & mask).sum()) for label, mask in masks.items()}
        for i, row in enumerate(rows):
            if not row["low_crack"] or row["crack_bucket"] != "small":
                continue
            d = {}
            for label in (CLASS_NAMES[0], BG):
                n = reference_counts.get(label, 0)
                exclude = int(train[i] and all_labels[i] == label)
                # Leave one point out without materializing the reference matrix per query.
                d[label] = np.linalg.norm(x[i] - centers[label]) * n/(n-exclude) if n > exclude else None
            crack, bg = d.values()
            nearest = None if None in (crack, bg) else ("Crack" if crack < bg else BG if bg < crack else "tie")
            tables["low_confidence_analysis"].append(dict(**base, split=row["split"], image_id=row["image_id"],
                gt_id=row["crack_gt"], anchor=row["anchor"], foreground=row["foreground"], iou=row["crack_iou"],
                assigned_label=row["label"] if row["foreground"] else None,
                score=row["crack_conf"], target=row["target_score"], crack_distance=crack, bg_distance=bg, nearest=nearest))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def finish(out, tables):
    lines = ["# 分类特征诊断", "", "下表为训练集拟合、验证集评估的 ROC-AUC / PR-AUC。缺少任一类时显示 —。",
             "各尺度独立拟合。背景经过分层抽样，PR-AUC 和 Precision 依赖采样比例。训练集指标仅为拟合内参考。",
             "先对照训练与验证可分性及中心漂移，再比较同一批候选的 Neck 与分类特征。线性可分性不能单独证明监督异常。",
             "", "|模型|输入|分支|层|特征|裂缝/背景|裂缝/水渍|小裂缝/背景|小裂缝/小水渍|",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in ("separability", "linear_probe", "distribution_shift", "low_confidence_analysis"):
        rows = tables[name]
        fields = list(dict.fromkeys(k for row in rows for k in row))
        if not fields and name == "low_confidence_analysis":
            fields = ("model imgsz branch level stage channels split image_id gt_id anchor foreground iou "
                      "assigned_label score target crack_distance bg_distance nearest").split()
        with (out/f"{name}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fields or ["model", "imgsz", "branch", "level", "stage", "split", "status"])
            writer.writeheader()
            writer.writerows(rows)
    grouped = {}
    for r in tables["linear_probe"]:
        if r["split"] == "val":
            key = tuple(str(r[k]) for k in ("model", "imgsz", "branch", "level", "stage"))
            grouped.setdefault(key, []).append(f"{r['roc_auc']:.3f} / {r['pr_auc']:.3f}" if r["status"] == "ok" else "—")
    for key, scores in grouped.items():
        lines.append("|"+"|".join((*key, *scores))+"|")
    lines += ["", "## 定位正确的低分小裂缝", "",
              "按点计数，比较到训练集裂缝和背景中心的标准化欧氏距离。只统计两个中心均可用的验证点。",
              "原分类头在相同样本上的排序指标见 linear_probe.csv 的 native_roc_auc 和 native_pr_auc。", "",
              "|模型|输入|分支|层|特征|更近裂缝/有效点|仅 H8_50|排除 H8_50|",
              "|---|---|---|---|---|---|---|---|"]
    counts = {}
    for row in tables["low_confidence_analysis"]:
        if row["split"] != "val" or row["nearest"] is None:
            continue
        key = tuple(str(row[k]) for k in ("model", "imgsz", "branch", "level", "stage"))
        special = Path(row["image_id"]).stem.casefold() == "h8_50"
        group = counts.setdefault(key, np.zeros((3, 2), dtype=int))
        group[[0, 1 if special else 2]] += (row["nearest"] == "Crack", 1)
    for key, values in counts.items():
        lines.append("|"+"|".join((*key, *(f"{a}/{b}" if b else "—" for a, b in values)))+"|")
    if not counts:
        lines.append("\n无可比较的验证点。")
    (out/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf8")
