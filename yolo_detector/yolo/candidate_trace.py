"""Replay native end-to-end caps on the exact same one-to-one decoded tensor."""
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou

from yolo_detector.yolo.confidence import FLOOR
from yolo_detector.yolo.dual_bn import KeyProbe


def replay(head, decoded, cap):
    """Check both actual native Top-K stages, including tie selection and order."""
    scores = decoded[..., 4:]
    k = min(cap, scores.shape[1])
    anchors = scores.max(-1).values.topk(k).indices
    pool = scores.gather(1, anchors[..., None].expand(-1, -1, head.nc))
    values, pairs = pool.flatten(1).topk(k)
    ids = anchors.gather(1, pairs // head.nc)
    classes = pairs % head.nc
    with patch.object(head, "max_det", cap):
        native = head.postprocess(decoded)
        actual = head.get_topk_index(scores, cap)
    if not all(torch.equal(a.squeeze(-1), b) for a, b in zip(actual, (values, classes, ids))):
        raise RuntimeError("Installed Detect changed anchor or class sorting")
    expected = torch.cat((decoded[0, ids[0], :4], values.T, classes.T), 1)
    if not torch.equal(expected, native[0]):
        raise RuntimeError("Unexpected Detect postprocess")
    args = SimpleNamespace(task="detect", conf=FLOOR, iou=.5, max_det=cap, single_cls=False, agnostic_nms=False)
    final = DetectionValidator.postprocess(SimpleNamespace(args=args, end2end=True), native)[0]
    keep = values[0] > FLOOR
    rows = torch.cat((final["bboxes"], final["conf"][:, None], final["cls"][:, None]), 1)
    if not torch.equal(rows, expected[keep]):
        raise RuntimeError("External validator is not strict score filtering without NMS")
    return anchors[0], (ids * head.nc + classes)[0], rows


def gt_evidence(boxes, scores, iou, labels, stages):
    """Dense evidence before the floor. Ranks use 1 + number strictly higher."""
    evidence = []
    background = iou.max(0, initial=0) < .1
    winners = scores.argmax(1)
    for overlap, cls in zip(iou, labels, strict=True):
        hits = np.flatnonzero(overlap >= .5)
        row = dict(max_iou=float(overlap.max(initial=0)), max_same_iou=float(overlap.max(initial=0)),
                   max_argmax_same_iou=float(overlap[winners == cls].max(initial=0)),
                   correct_count=len(hits), best_score=None, global_rank=None, class_rank=None,
                   best_box=None, best_class=None, best_iou=None, other_score=None,
                   crack_background_ahead=None, stages={})
        for c in range(3):
            row[f"ahead_class_{c}"] = None
        if hits.size:
            a = hits[scores[hits, cls].argmax()]
            score = scores[a, cls]
            ahead = scores > score
            other = np.delete(scores[hits], cls, axis=1).max()
            row.update(best_box=boxes[a].tolist(), best_class=int(winners[a]), best_iou=float(overlap[a]),
                       best_score=float(score), other_score=float(other), global_rank=int(ahead.sum()) + 1,
                       class_rank=int(ahead[:, cls].sum()) + 1,
                       crack_background_ahead=int(ahead[background, 0].sum()),
                       **{f"ahead_class_{c}": int(ahead[:, c].sum()) for c in range(3)})
            for key, (anchors, pairs) in stages.items():
                anchor_pass = np.isin(hits, anchors)
                pair_pass = np.isin(hits * 3 + cls, pairs)
                row["stages"][key] = dict(best_anchor=bool(a in anchors), best_pair=bool(a*3 + cls in pairs),
                    anchor_score=float(scores[hits[anchor_pass], cls].max(initial=0)),
                    pair_score=float(scores[hits[pair_pass], cls].max(initial=0)),
                    anchor_hits=int(anchor_pass.sum()), pair_hits=int(pair_pass.sum()))
        evidence.append(row)
    return evidence


def trace(head, decoded, gt, caps, destination):
    if decoded.shape[0] != 1 or decoded.shape[2] != 7 or not torch.isfinite(decoded).all():
        raise ValueError("Expected finite [1,A,7] native predictions")
    boxes, scores = decoded[0].split((4, 3), -1)
    overlap = box_iou(gt["bboxes"], boxes).cpu().numpy()
    arrays, stages, audit = {}, {}, {}
    # Geometric background and ranks use the full dense pool, even for capped runs.
    dense = scores.cpu().numpy()
    global_sorted = np.sort(dense.ravel())
    crack_sorted = np.sort(dense[:, 0])
    for cap in caps:
        key = str(cap)
        if key == "raw":
            # No anchor reduction, argmax, Top-K or external NMS. Sort only after filtering.
            flat = scores.flatten()
            ids = torch.where(flat > FLOOR)[0]
            ids = ids[flat[ids].argsort(descending=True, stable=True)]
            rows = torch.cat((boxes[ids // 3], flat[ids, None], (ids % 3)[:, None]), 1)
            first, second = len(scores), scores.numel()
        else:
            anchors, pairs, rows = replay(head, decoded, cap)
            first, second = len(anchors), len(pairs)
            stages[key] = anchors.cpu().numpy(), pairs.cpu().numpy()
            ids = pairs[scores.flatten()[pairs] > FLOOR]
        arrays[key] = rows.cpu().numpy()
        arrays[key + "_anchors"] = (ids // 3).cpu().numpy()
        crack_scores = arrays[key][arrays[key][:, 5] == 0, 4]
        for scope, pool in (("global", global_sorted), ("class", crack_sorted)):
            arrays[key + "_" + scope] = len(pool) + 1 - np.searchsorted(pool, crack_scores, side="right")
        audit[key] = dict(decoded_shape=list(decoded.shape), anchors=len(scores), pairs=scores.numel(),
                          kept_anchors=first, dropped_anchors=len(scores)-first, pool_shape=[1, first, 3],
                          dropped_with_anchors=(len(scores)-first)*3, dropped_pairs=first*3-second,
                          detect_shape=[1, second, 6], dropped_floor=second-len(rows), dropped_external_cap=0,
                          final_shape=list(rows.shape), final=len(rows), min_score=float(rows[:, 4].min()) if len(rows) else None)
    # Store only post-floor predictions and sparse overlap columns, never dense logits.
    ids = np.unique(np.concatenate([arrays[str(k)+"_anchors"] for k in caps]))
    arrays.update(ids=ids, overlaps=overlap[:, ids])
    np.savez_compressed(destination, **arrays)
    evidence = gt_evidence(boxes.cpu().numpy(), dense, overlap, gt["cls"].int().tolist(), stages)
    return dict(audit=audit, evidence=evidence, shard=destination.name)


class Observer:
    def __init__(self, caps, folder, mode=None, calibration=None):
        self.caps, self.folder = caps, folder
        self.mode, self.calibration = mode, calibration
        self.index = 0

    @contextmanager
    def observe(self, backend):
        network = getattr(getattr(backend, "backend", backend), "model", backend)
        self.head = head = network.model[-1]
        if not head.end2end or head.agnostic_nms or head.export or head.max_det != 300:
            raise RuntimeError("Expected non-export, non-agnostic end-to-end Detect(max_det=300)")
        with ExitStack() as stack:
            if self.mode:
                self.probe = stack.enter_context(KeyProbe(network.model[23], self.mode, self.calibration).observe())
                if self.probe.original != self.calibration["original"]:
                    raise RuntimeError("Key BN differs from calibration checkpoint")
            stack.enter_context(head.register_forward_hook(self.capture))
            yield

    def capture(self, head, inputs, output):
        native, branches = output
        one = branches["one2one"]
        self.branch_shapes = {name: {k: list(v.shape) for k, v in branch.items() if torch.is_tensor(v)}
                              for name, branch in branches.items()}
        self.branch_shapes["feature_maps"] = [list(v.shape) for v in one["feats"]]
        self.decoded = head._inference(one).transpose(1, 2)
        if not torch.equal(native, head.postprocess(self.decoded)):
            raise RuntimeError("Native decoded replay differs from actual Detect output")

    def fields(self, index, gt):
        from yolo_detector.scripts.eval_resolution import resized

        if index != 0:
            raise ValueError("Requires batch=1")
        self.index += 1
        row = trace(self.head, self.decoded, gt, self.caps, self.folder / f"{self.index}.npz")
        self.decoded = None
        row.update(branches=self.branch_shapes, shape=list(gt["imgsz"]), pad=list(gt["ratio_pad"][1]),
                   original=list(gt["ori_shape"]))
        if self.mode:
            row["moments"] = self.probe.measure(row["shape"], row["pad"], resized(row["original"], 960))
        return row


def materialize(record, folder, cap):
    with np.load(folder / record["shard"]) as data:
        key = str(cap)
        rows = data[key]
        ids = np.searchsorted(data["ids"], data[key + "_anchors"])
        result = dict(record, boxes=rows[:, :4], scores=rows[:, 4], classes=rows[:, 5].astype(int),
                      iou=data["overlaps"][:, ids],
                      crack_global=data[key + "_global"], crack_class=data[key + "_class"])
    if cap == 300:
        for field in ("boxes", "scores", "classes", "iou"):
            if not np.array_equal(np.asarray(record[field]).reshape(result[field].shape), result[field]):
                raise RuntimeError(f"Native validator mismatch in {field}")
    return result
