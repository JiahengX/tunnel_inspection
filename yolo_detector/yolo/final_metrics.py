"""Paper tables. Operating-point matching and AP use separate prediction masks."""

import numpy as np

from yolo_detector.dataset_config import CLASS_NAMES
from yolo_detector.yolo.recall_sweep import evaluate_threshold, f_score, native_curves, safe_ratio


def operating(images, conf):
    _, matrix, sizes = evaluate_threshold(images, conf, .5, (32, 96), compute_ap=False)
    counts = np.asarray(matrix)
    tp = np.diag(counts)[:-1]
    support = counts.sum(0)[:-1]
    fp = counts.sum(1)[:-1] - tp
    rows = []
    for i, label in enumerate((*CLASS_NAMES, "micro")):
        t, f, n = (int(a[i] if i < len(CLASS_NAMES) else a.sum()) for a in (tp, fp, support))
        p, r = safe_ratio(t, t + f), safe_ratio(t, n)
        rows.append(dict(group=label, precision=p, recall=r, f1=f_score(p, r, 1), f2=f_score(p, r, 2),
                         tp=t, fp=f, fn=n-t, fppi=f / len(images)))
    classes = rows[:-1]
    for label, weights in (("macro", None), ("weighted", support)):
        averaged = {k: float(np.average([row[k] for row in classes], weights=weights))
                    if weights is None or weights.sum() else 0. for k in ("precision", "recall", "f1", "f2")}
        rows.append(dict(group=label, **averaged, tp=None, fp=None, fn=None, fppi=None))
    for row in sizes:
        row["fn_count"] = row["gt_count"] - row["tp_count"]
    return rows, matrix, sizes


def report(images, directory, conf=.15):
    import matplotlib.pyplot as plt

    rows, matrix, sizes = operating(images, conf)
    result = native_curves(images, [np.ones_like(i.scores, dtype=bool) for i in images])
    ap = {}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), layout="constrained")
    if result is not None:
        values, ids, precision, recall, f1, x, pr = result[5:12]
        for i, k in enumerate(ids):
            ap[CLASS_NAMES[k]] = values[i]
        ap["macro"] = values.mean(axis=0)
        # Ultralytics omits PR rows for classes with no predictions.
        present = set(np.concatenate([i.classes for i in images]))
        j = 0
        for i, k in enumerate(ids):
            curve = pr[j] if k in present else np.zeros_like(x)
            j += int(k in present)
            for axis, y in zip(axes, (curve, precision[i], recall[i], f1[i])):
                axis.plot(x, y, label=CLASS_NAMES[k])
        axes[0].legend()
    for axis, title in zip(axes, ("PR @ IoU .50", "Precision", "Recall", "F1")):
        axis.set(title=title, xlabel="Recall" if axis is axes[0] else "Confidence", ylim=(0, 1.01))
    fig.savefig(directory / "curves.png")
    plt.close(fig)
    for row in rows:
        vals = ap.get(row["group"])
        if vals is None and (row["group"] == "macro" or (row["group"] in CLASS_NAMES and (row["tp"] or row["fn"]))):
            vals = np.zeros(10)
        row.update(map50=float(vals[0]) if vals is not None else None,
                   map50_95=float(vals.mean()) if vals is not None else None)
    fig, ax = plt.subplots(layout="constrained")
    labels = (*CLASS_NAMES, "Background")
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(4), yticks=range(4), xticklabels=labels, yticklabels=labels,
           xlabel="True", ylabel="Predicted", title=f"Confidence > {conf:g}, IoU ≥ 0.5")
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center", color="darkorange")
    fig.savefig(directory / "confusion.png")
    plt.close(fig)
    return rows, matrix, sizes
