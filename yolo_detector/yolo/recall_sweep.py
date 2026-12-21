"""Recall diagnostics over cached native YOLO validation detections."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from yolo_detector.dataset_config import CLASS_NAMES


CLASS_PREFIXES = ("crack", "spalling", "water_stain")
SIZE_NAMES = ("small", "medium", "large")
NC = len(CLASS_NAMES)


def safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def f_score(precision: float, recall: float, beta: int) -> float:
    return safe_ratio((1 + beta**2) * precision * recall, beta**2 * precision + recall)


@dataclass
class ImageDetections:
    scores: np.ndarray
    classes: np.ndarray
    gt_classes: np.ndarray
    gt_sizes: np.ndarray
    iou: np.ndarray
    same_pairs: list[tuple[int, int]]
    wrong_pairs: list[tuple[int, int]]

    @classmethod
    def from_record(cls, record: dict, match_iou: float) -> ImageDetections:
        scores = np.asarray(record["scores"], dtype=np.float32)
        classes = np.asarray(record["classes"], dtype=np.int64)
        gt_classes = np.asarray(record["gt_classes"], dtype=np.int64)
        gt_sizes = np.asarray(record["gt_sizes"], dtype=np.float32)
        iou = np.asarray(record["iou"], dtype=np.float32).reshape(len(gt_classes), len(scores))
        gt, pred = np.nonzero(iou >= match_iou)
        order = np.lexsort((pred, gt, -scores[pred], -iou[gt, pred]))
        same_pairs, wrong_pairs = [], []
        for g, p in zip(gt[order].tolist(), pred[order].tolist()):
            (same_pairs if gt_classes[g] == classes[p] else wrong_pairs).append((g, p))
        return cls(scores, classes, gt_classes, gt_sizes, iou, same_pairs, wrong_pairs)

    def match(self, active: np.ndarray, *, include_wrong_class: bool = True, tp_pairs=None):
        """Match same-class detections first, then attribute eligible wrong-class pairs."""
        matched_gt = set()
        matched_predictions = set()
        correct_gt = set()
        confusion = []
        for g, p in self.same_pairs:
            if active[p] and g not in matched_gt and p not in matched_predictions:
                matched_gt.add(g)
                matched_predictions.add(p)
                correct_gt.add(g)
                if tp_pairs is not None:
                    tp_pairs[g] = p
                confusion.append((self.classes[p], self.gt_classes[g]))
        if include_wrong_class:
            for g, p in self.wrong_pairs:
                if active[p] and g not in matched_gt and p not in matched_predictions:
                    matched_gt.add(g)
                    matched_predictions.add(p)
                    confusion.append((self.classes[p], self.gt_classes[g]))
            confusion.extend((self.classes[p], NC) for p in np.flatnonzero(active) if p not in matched_predictions)
            confusion.extend((NC, c) for g, c in enumerate(self.gt_classes) if g not in matched_gt)
        return correct_gt, confusion


def matrix_metrics(matrix: np.ndarray) -> dict:
    """Extract operating-point metrics from predicted-row / true-column counts."""
    foreground = matrix[:NC, :NC]
    tp = np.diag(foreground)
    predicted = matrix[:NC, :].sum(axis=1)
    actual = matrix[:, :NC].sum(axis=0)
    output = {}
    for index, prefix in enumerate(CLASS_PREFIXES):
        precision = safe_ratio(tp[index], predicted[index])
        recall = safe_ratio(tp[index], actual[index])
        output.update({
            f"{prefix}_precision": precision, f"{prefix}_recall": recall,
            f"{prefix}_f1": f_score(precision, recall, 1), f"{prefix}_f2": f_score(precision, recall, 2),
        })
    for metric in ("precision", "recall", "f1", "f2"):
        output[metric] = float(np.mean([output[f"{prefix}_{metric}"] for prefix in CLASS_PREFIXES]))
    total_tp = int(tp.sum())
    background_fp = int(matrix[:NC, NC].sum())
    wrong_class_fp = int(foreground.sum()) - total_tp
    micro_precision = safe_ratio(total_tp, predicted.sum())
    micro_recall = safe_ratio(total_tp, actual.sum())
    return {
        **output, "tp_count": total_tp, "fn_count": int(actual.sum()) - total_tp,
        "background_fp_count": background_fp, "wrong_class_fp_count": wrong_class_fp,
        "total_fp_count": background_fp + wrong_class_fp,
        "micro_precision": micro_precision, "micro_recall": micro_recall,
        "micro_f2": f_score(micro_precision, micro_recall, 2),
    }


def native_ap(images: list[ImageDetections], active_masks: list[np.ndarray]) -> tuple[float, float]:
    """Reuse native validation AP and matching on the retained detections."""
    result = native_curves(images, active_masks)
    if result is None:
        return 0.0, 0.0
    ap = result[5]
    return float(ap[:, 0].mean()), float(ap.mean())


def native_curves(images, active_masks):
    """Full Ultralytics per-class AP and curves for a given candidate set."""
    import torch
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class

    gt = np.concatenate([image.gt_classes for image in images])
    if not gt.size or not any(mask.any() for mask in active_masks):
        return None
    settings = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    correct = [
        BaseValidator.match_predictions(
            settings, torch.from_numpy(image.classes[active]), torch.from_numpy(image.gt_classes),
            torch.from_numpy(image.iou[:, active]),
        ).numpy()
        for image, active in zip(images, active_masks)
    ]
    return ap_per_class(
        np.concatenate(correct),
        np.concatenate([image.scores[active] for image, active in zip(images, active_masks)]),
        np.concatenate([image.classes[active] for image, active in zip(images, active_masks)]),
        gt,
    )


def evaluate_threshold(images: list[ImageDetections], conf: float, match_iou: float, size_edges: tuple, *, compute_ap=True):
    matrix = np.zeros((NC + 1, NC + 1), dtype=np.int64)
    size_counts = np.zeros((NC, len(SIZE_NAMES), 3), dtype=np.int64)  # GT, TP, covered
    active_masks = []
    for image in images:
        active = image.scores > conf
        active_masks.append(active)
        correct_gt, confusion = image.match(active)
        for predicted, actual in confusion:
            matrix[predicted, actual] += 1
        covered = (image.iou[:, active] >= match_iou).any(axis=1)
        buckets = np.searchsorted(size_edges, image.gt_sizes, side="right")
        for index, (class_id, bucket) in enumerate(zip(image.gt_classes, buckets)):
            size_counts[class_id, bucket] += (1, index in correct_gt, covered[index])
    metrics = matrix_metrics(matrix)
    map50, map50_95 = native_ap(images, active_masks) if compute_ap else (None, None)
    metrics.update({
        "map50": map50, "map50_95": map50_95,
        "fp_per_image": safe_ratio(metrics["total_fp_count"], len(images)),
        "gt_coverage": safe_ratio(size_counts[:, :, 2].sum(), size_counts[:, :, 0].sum()),
    })
    for index, prefix in enumerate(CLASS_PREFIXES):
        metrics[f"{prefix}_gt_coverage"] = safe_ratio(size_counts[index, :, 2].sum(), size_counts[index, :, 0].sum())

    size_rows = []
    for label, counts in (("overall", size_counts.sum(axis=0)), *zip(CLASS_NAMES, size_counts)):
        for size, (gt, tp, cover) in zip(SIZE_NAMES, counts):
            size_rows.append({
                "class": label, "size": size, "gt_count": int(gt), "tp_count": int(tp),
                "covered_count": int(cover), "recall": safe_ratio(tp, gt) if gt else None,
                "gt_coverage": safe_ratio(cover, gt) if gt else None,
            })
    return metrics, matrix.tolist(), size_rows


def score_states(images: list[ImageDetections], floor: float):
    """Yield strict score thresholds with per-class prediction and TP counts."""
    # Aggregate per-image deltas once. A score boundary is evaluated before adding
    # detections at that score, consistent with the strict confidence comparison.
    events = defaultdict(lambda: np.zeros((2, NC), dtype=np.int64))
    for image in images:
        active = np.zeros(len(image.scores), dtype=bool)
        previous = np.zeros(NC, dtype=np.int64)
        candidate_predictions = {p for _, p in image.same_pairs}
        order = np.argsort(-image.scores, kind="stable")
        order = order[image.scores[order] > floor]
        sorted_scores = image.scores[order]
        for indices in np.split(order, np.flatnonzero(np.diff(sorted_scores)) + 1):
            if not indices.size:
                continue
            active[indices] = True
            delta = events[float(image.scores[indices[0]])]
            delta[0] += np.bincount(image.classes[indices], minlength=NC)
            if candidate_predictions.intersection(indices.tolist()):
                correct_gt, _ = image.match(active, include_wrong_class=False)
                counts = np.bincount(image.gt_classes[list(correct_gt)], minlength=NC)
                delta[1] += counts - previous
                previous = counts

    state = np.zeros((2, NC), dtype=np.int64)
    for confidence in sorted({1., floor, *events}, reverse=True):
        if confidence < floor:
            break
        yield confidence, state[0].copy(), state[1].copy()
        if confidence in events:
            state += events[confidence]


def recall_at_budgets(images: list[ImageDetections], floor: float, budgets: list[tuple[str, float]]) -> list[dict]:
    """Find the best micro Recall under each cost over every observed score boundary."""
    gt = np.bincount(np.concatenate([image.gt_classes for image in images]), minlength=NC)
    best: dict[tuple[str, float], dict] = {}
    for confidence, predicted, correct in score_states(images, floor):
        tp = int(correct.sum())
        fp = int(predicted.sum()) - tp
        for unit, budget in budgets:
            cost = fp if unit == "total_fp" else fp / len(images)
            current = best.get((unit, budget))
            if cost <= budget and (current is None or (tp, -fp) > (current["tp_count"], -current["total_fp_count"])):
                best[unit, budget] = {
                    "budget_type": unit, "budget": budget, "conf": confidence,
                    "tp_count": tp, "total_fp_count": fp, "fp_per_image": fp / len(images),
                    "recall": safe_ratio(tp, gt.sum()),
                    **{
                        f"{prefix}_recall": safe_ratio(correct[i], gt[i]) if gt[i] else None
                        for i, prefix in enumerate(CLASS_PREFIXES)
                    },
                }
    return list(best.values())
