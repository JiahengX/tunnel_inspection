"""Frozen YOLO26 assignment and dense candidate diagnostics (no training)."""
import argparse
import inspect
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import ultralytics
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.utils.loss import E2ELoss
from ultralytics.utils.metrics import box_iou
from ultralytics.utils import metrics

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from yolo_detector.scripts import eval_conf_sweep as sweep
from yolo_detector.scripts import final_experiments as final
from yolo_detector.yolo.crack_ablation import CELLS, COMPARISON_MODELS, contrasts
from yolo_detector.scripts.diagnose_model import frame, make_batch
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.candidate_trace import replay
from yolo_detector.yolo.crack_loss import criterion_for, weight_elements

BRANCHES = ("one2many", "one2one")


def split_paths(args):
    print("Reading dataset splits...", flush=True)
    val,names = sweep._dataset_split(sweep.resolve_path(args.data),"val")
    train,train_names = sweep._dataset_split(sweep.resolve_path(args.train_data),"train")
    if names != train_names or names != dict(enumerate(sweep.CLASS_NAMES)):
        raise RuntimeError("Unexpected classes")
    if set(train) & set(val) or {x.stem for x in train} & {x.stem for x in val}:
        raise RuntimeError("Train/val overlap")
    print("Dataset split checks passed.", flush=True)
    train = sorted(train)
    rng = np.random.default_rng(args.seed)
    train = [train[i] for i in sorted(rng.choice(len(train),min(args.train_limit,len(train)),replace=False))]
    return {"val":val[:args.val_limit or None],"train":train}


def gt_geometry(gt, imgsz):
    wh = (gt[3:5] - gt[1:3]) * 960 / imgsz
    size = float(np.sqrt(np.prod(wh)))
    return size, "small" if size < 32 else "medium" if size < 96 else "large", float(min(wh))


def stats(values):
    v = values.detach().float().cpu().numpy()
    return dict(mean=float(v.mean()) if v.size else None,
                p10=float(np.quantile(v, .1)) if v.size else None,
                median=float(np.median(v)) if v.size else None,
                p90=float(np.quantile(v, .9)) if v.size else None)


def probe(criterion, raw, batch):
    assigner = criterion.assigner
    observed = {}
    original = assigner.select_candidates_in_gts

    def candidates(*args, **kwargs):
        result = original(*args, **kwargs)
        observed["candidate"] = result.detach().clone()
        return result

    def capture(module, inputs, output):
        observed.update(inputs=inputs, output=output)

    with patch.object(assigner, "select_candidates_in_gts", candidates), assigner.register_forward_hook(capture):
        criterion(raw, batch)
    if "output" not in observed:
        raise RuntimeError("Native assignment was not captured")
    return observed


def rows_for(observed, raw, criterion, f, tag, tables):
    scores, boxes, anchors, labels, gt_boxes, valid = observed["inputs"][:6]
    _, _, targets, fg, ids = observed["output"]
    fg, ids = fg[0].bool(), ids[0].long()
    targets = targets[0]
    logits = raw["scores"][0].transpose(0, 1).float()
    if logits.shape != targets.shape:
        raise RuntimeError("Unexpected classification layout")
    weight = getattr(criterion, "crack_pos_weight", 1.0)
    assigned_labels = observed["output"][0][0].long()
    native_bce = criterion.bce(logits, targets.float())
    bce = weight_elements(native_bce, assigned_labels, fg, weight)
    native_grad = logits.sigmoid() - targets
    grad = weight_elements(native_grad, assigned_labels, fg, weight)
    normalizer = max(float(targets.sum()), 1.)
    sizes = [int(x.shape[-2] * x.shape[-1]) for x in raw["feats"]]
    strides = criterion.stride.tolist()
    if sum(sizes) != len(fg) or len(sizes) != len(strides):
        raise RuntimeError("Feature level layout mismatch")
    levels = torch.repeat_interleave(torch.arange(len(sizes), device=fg.device),
                                    torch.tensor(sizes, device=fg.device))
    if int(valid.sum()) != len(f["gt"]):
        raise RuntimeError("GT order/count mismatch")
    if len(f["gt"]) and "candidate" not in observed:
        raise RuntimeError("Native candidate mask not captured")
    candidate = observed.get("candidate")
    for g, gt in enumerate(f["gt"]):
        cls = int(gt[0])
        if int(labels[0,g].item()) != cls:
            raise RuntimeError("GT class order mismatch")
        positive = fg & (ids == g)
        inside = candidate[0,g].bool()
        target = targets[positive, cls]
        pred = boxes[0,positive]
        truth = gt_boxes[0,g:g+1]
        iou = box_iou(truth, pred).flatten()
        ciou = metrics.bbox_iou(truth, pred, xywh=False, CIoU=True).flatten()
        size, bucket, short = gt_geometry(gt, tag["imgsz"])
        row = dict(**tag, gt_index=g, cls=sweep.CLASS_NAMES[cls], size_960=size,
                   bucket=bucket, short_960=short, candidates=int(inside.sum()),
                   positives=int(positive.sum()), target_sum=float(target.sum()),
                   crack_pos_weight=weight,
                   positive_bce=float(bce[positive,cls].sum()) / normalizer,
                   positive_grad_abs=float(grad[positive, cls].abs().sum()) / normalizer,
                   native_positive_grad_abs=float(native_grad[positive, cls].abs().sum()) / normalizer)
        for level in range(2, 6):
            stride = 2**level
            mask = levels == strides.index(stride) if stride in strides else None
            row[f"P{level}_candidates"] = int((inside & mask).sum()) if mask is not None else None
            row[f"P{level}_positives"] = int((positive & mask).sum()) if mask is not None else None
        for name, values in (("target",target),("iou",iou),("ciou",ciou),
                             ("score",scores[0,positive,cls])):
            row.update({name+"_"+k:v for k,v in stats(values).items()})
        tables["gt"].append(row)
    for cls, label in enumerate(sweep.CLASS_NAMES):
        # Assigned class with a zero soft target remains foreground, not background.
        assigned = assigned_labels == cls
        positive = fg & assigned
        for name, mask in (("assigned_class",positive),("other_foreground",fg & ~assigned),
                           ("background",~fg)):
            tables["classification"].append(dict(**tag, cls=label, component=name,
                count=int(mask.sum()), bce_sum=float(bce[mask,cls].sum()),
                bce_normalized=float(bce[mask,cls].sum())/normalizer,
                normalizer=normalizer, crack_pos_weight=weight,
                native_bce_sum=float(native_bce[mask,cls].sum()),
                native_logit_gradient_abs_sum=float(native_grad[mask,cls].abs().sum())/normalizer,
                logit_gradient_abs_sum=float(grad[mask,cls].abs().sum())/normalizer))


def dense_rows(head, raw, f, tag, tables):
    decoded = head._inference(raw).transpose(1,2)
    boxes, scores = decoded[0,:,:4], decoded[0,:,4:]
    gt = torch.as_tensor(f["gt"], device=boxes.device)
    overlaps = box_iou(gt[:,1:], boxes)
    stages = {"raw": None}
    if tag["branch"] == "one2one":
        for cap in (300,1000):
            anchors, pairs, _ = replay(head, decoded, cap)
            stages[f"anchor_{cap}"] = anchors
            stages[f"pair_{cap}"] = pairs
    for g, label in enumerate(gt[:,0].long()):
        cls = int(label)
        hits = overlaps[g] >= .5
        for stage, selected in stages.items():
            if selected is None:
                mask = hits
            else:
                mask = torch.zeros_like(hits)
                if stage.startswith("pair"):
                    mask[selected[selected % head.nc == cls] // head.nc] = True
                else:
                    mask[selected] = True
                mask &= hits
            values = scores[mask,cls]
            tables["dense"].append(dict(**tag, gt_index=g, cls=sweep.CLASS_NAMES[cls],
                stage=stage, max_iou=float(overlaps[g].max()), hits=int(mask.sum()),
                best_score=float(values.max()) if values.numel() else None,
                **{f"hits_gt_{str(t).replace('.','_')}":int((values>t).sum())
                   for t in (.001,.003,.005,.01,.03,.05,.1,.15)}))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("model","imgsz","split","branch","cls","bucket"))].append(row)
    for key, group in groups.items():
        row = dict(zip(("model","imgsz","split","branch","cls","bucket"),key))
        row.update(gt_count=len(group), zero_positive=sum(r["positives"]==0 for r in group))
        for field in ("candidates","positives","positive_grad_abs","native_positive_grad_abs","target_sum","target_mean","iou_mean","ciou_mean",
                      "score_mean","P2_positives","P3_positives","P4_positives","P5_positives"):
            values = [r[field] for r in group if r[field] is not None]
            row[field+"_mean"] = float(np.mean(values)) if values else None
        yield row


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--checkpoint", nargs=2, action="append", metavar=("LABEL","PATH"))
    selection.add_argument("--models", nargs="+", choices=COMPARISON_MODELS)
    p.add_argument("--runs", type=Path, default=sweep.DEFAULT_MODELS_ROOT)
    p.add_argument("--imgsz", nargs="+", type=int, default=[960,1536])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data", type=Path, default=sweep.AUGMENTED_DATA_YAML)
    p.add_argument("--train-data", type=Path, default=Path("data/derived/yolo/original/data.yaml"))
    p.add_argument("--train-limit", type=int, default=64)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("outputs/yolo/analysis/assigner"))
    args = p.parse_args()
    if ultralytics.__version__ != "8.4.101":
        raise RuntimeError("Expected Ultralytics 8.4.101; inspect implementation before changing version")
    if min(args.train_limit,args.val_limit,args.seed)<0 or any(s<32 or s%32 for s in args.imgsz):
        p.error("Invalid limit, seed or resolution")
    experiments = {label: final.R2 if label == "r2" else label for label in COMPARISON_MODELS}
    if args.models:
        args.checkpoint = [(label, args.runs / experiments[label] / "weights/best.pt") for label in args.models]
    if len({x[0] for x in args.checkpoint}) != len(args.checkpoint):
        p.error("Duplicate checkpoint label")
    paths = split_paths(args)
    args.output.mkdir(parents=True,exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="probe-",dir=args.output))
    tables = defaultdict(list)
    settings = dict(args=vars(args), ultralytics=ultralytics.__version__, torch=torch.__version__,
                    geometry="square LetterBox, eval FP32, batch1, no augmentation",
                    loss="per-branch checkpoint-weighted BCE and direct logit gradients / native target sum clamp, before gains and E2E mixing; recomputed",
                    dense="per-GT coverage, not one-to-one TP; o2m raw only; o2o native cap replay",
                    paths=paths, checkpoints=[], implementation=[])
    for name,path in args.checkpoint:
        path = sweep.resolve_run_checkpoint(sweep.resolve_path(Path(path)))
        print("Loading checkpoint:", name, path, flush=True)
        wrapper = load_yolo(path)
        if name in experiments or name == final.R2:
            experiment = experiments.get(name, name)
            final.inspect_checkpoint(path, experiment, 0, final.config(experiment), wrapper)
        model = wrapper.model.float().to(args.device).eval()
        head = model.model[-1]
        if (not head.end2end or head.cv3 is None or model.stride.tolist() not in ([8, 16, 32], [4, 8, 16, 32])
                or model.names != dict(enumerate(sweep.CLASS_NAMES))):
            raise RuntimeError("Expected unfused three-class P3-P5 or P2-P5 end-to-end model")
        original = model.args
        model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, **(original if isinstance(original,dict) else vars(original))})
        criterion = criterion_for(model)
        weight = getattr(model, "crack_pos_weight", 1.0)
        settings["checkpoints"].append(dict(label=name,strides=model.stride.tolist(),crack_pos_weight=weight,path=str(path),sha256=sweep.sha256(path),
                                           train_args=(wrapper.ckpt or {}).get("train_args"),
                                           epoch=(wrapper.ckpt or {}).get("epoch")))
        for branch in BRANCHES:
            loss = getattr(criterion,branch)
            a = loss.assigner
            settings["implementation"].append(dict(model=name,branch=branch,
                assigner=type(a).__name__, attributes={k:getattr(a,k,None) for k in ("topk","topk2","alpha","beta","stride","eps")},
                assigner_source=inspect.getsource(type(a)),loss_source=inspect.getsource(type(loss))))
        for size in args.imgsz:
            for split, items in paths.items():
                for i,path_image in enumerate(items):
                    f = frame(path_image,size,i)
                    x,batch = make_batch([f],args.device)
                    raw = model(x)[1]
                    for branch in BRANCHES:
                        tag = dict(model=name,imgsz=size,split=split,image=str(path_image),branch=branch)
                        loss = getattr(criterion,branch)
                        observed = probe(loss,raw[branch],batch)
                        rows_for(observed,raw[branch],loss,f,tag,tables)
                        dense_rows(head,raw[branch],f,tag,tables)
                    if i%20==0:
                        print(name,size,split,i+1,len(items),flush=True)
        del model,wrapper,criterion,raw,observed,loss,head
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tables["summary"] = list(summarize(tables["gt"]))
    for special in (False, True):
        subset = "only_H8_50" if special else "without_H8_50"
        selected = (dict(row, split=subset) for row in tables["gt"] if row["split"] == "val"
                    and (Path(row["image"]).stem.casefold() == "h8_50") == special)
        tables["summary"].extend(summarize(selected))
    if set(CELLS).issubset(name for name, _ in args.checkpoint):
        fields = ("positives_mean", "target_mean_mean", "score_mean_mean",
                  "positive_grad_abs_mean", "native_positive_grad_abs_mean")
        tables["interactions"] = list(contrasts(tables["summary"], ("imgsz", "split", "branch", "cls", "bucket"),
                                                dict.fromkeys(fields, "descriptive")))
    for key,rows in tables.items():
        if rows:
            sweep.write_csv(rows,out/f"{key}.csv",tuple(rows[0]))
    sweep.write_json(out/"settings.json",json.loads(json.dumps(settings,default=str)))
    print("Assigner results:",out)


if __name__ == "__main__":
    main()
