"""Frozen YOLO26 classification probes, isolated by checkpoint, resolution, branch and level."""
import argparse
import csv
import json
import sys
import tempfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo_detector.scripts import diagnose_assigner as da
from yolo_detector.yolo import cls_probe

NAMES = da.sweep.CLASS_NAMES
LEVELS = ("P2", "P3", "P4", "P5")
DEFAULTS = ("p2_mapped", "p2_mapped_1536")


@contextmanager
def feature_hooks(head):
    """Keep only views from one unfused forward, in native flatten(2) order."""
    features = {}

    def neck(module, inputs):
        features.clear()
        features["neck"] = tuple(inputs[0])

    def capture(key):
        def before(module, inputs):
            features[key] = inputs[0]
        return before

    with ExitStack() as stack:
        stack.enter_context(head.register_forward_pre_hook(neck))
        for branch in da.BRANCHES:
            layers = getattr(head, branch)["cls_head"]
            if layers is None or len(layers) != 4:
                raise ValueError("Both unfused classification branches are required")
            for level, layer in zip(LEVELS, layers):
                conv = layer[-1]
                if not isinstance(conv, torch.nn.Conv2d) or conv.kernel_size != (1, 1) or conv.out_channels != 3:
                    raise ValueError("Unexpected final classification convolution")
                stack.enter_context(conv.register_forward_pre_hook(capture((branch, level))))
        yield features


def vectors(tensor, local):
    return tensor[0].flatten(1).T[local].detach().cpu().numpy()


def sample_points(observed, frame, size, rng, background, low):
    scores, boxes, anchors, labels, truth, valid = observed["inputs"][:6]
    _, _, targets, fg, ids = observed["output"]
    fg, ids, scores = fg[0].bool(), ids[0].long(), scores[0]
    gt = frame["gt"]
    low = float(np.float32(low))
    if int(valid.sum()) != len(gt) or labels[0, :, 0].tolist() != gt[:, 0].tolist():
        raise RuntimeError("Assigner GT order mismatch")
    # Stream GT overlaps: avoid keeping an extra G x A array on high-density images.
    maximum = scores.new_zeros(len(fg))
    crack_iou = torch.zeros_like(maximum)
    assigned_iou = torch.zeros_like(maximum)
    crack_id = torch.full_like(ids, -1)
    x, y = anchors.T
    left, top, right, bottom = frame["valid"]
    outside = (x >= left) & (x < right) & (y >= top) & (y < bottom)
    for g, item in enumerate(gt):
        overlap = da.box_iou(truth[0, g:g+1], boxes[0])[0]
        maximum = torch.maximum(maximum, overlap)
        assigned_iou = torch.where(ids == g, overlap, assigned_iou)
        _, x1, y1, x2, y2 = item.tolist()
        outside &= ~((x >= x1) & (x <= x2) & (y >= y1) & (y <= y2))
        if item[0] == 0:
            crack_id = torch.where(overlap > crack_iou, g, crack_id)
            crack_iou = torch.maximum(crack_iou, overlap)
    low_hit = (crack_iou >= .5) & (scores[:, 0] < low)
    bg = ~fg & outside & (maximum < .1)
    geometry = [da.gt_geometry(item, size) for item in gt]
    start = 0
    for level, stride in zip(LEVELS, (4, 8, 16, 32)):
        width = size // stride
        end = start + width**2
        sl = slice(start, end)
        keep = fg[sl] | low_hit[sl]
        hard = scores[sl, 0] >= low
        for mask in (bg[sl] & ~hard, bg[sl] & hard):
            pool = torch.where(mask)[0].cpu().numpy()
            chosen = rng.choice(pool, min(background, len(pool)), replace=False)
            keep[torch.as_tensor(chosen, device=fg.device)] = True
        local = torch.where(keep)[0]
        idx = local + start
        values = torch.stack((fg[idx], ids[idx], targets[0, idx].amax(1), assigned_iou[idx],
                              maximum[idx], low_hit[idx], crack_id[idx], crack_iou[idx], *scores[idx].T), 1)
        rows = []
        for j, row in zip(local.tolist(), values.tolist(), strict=True):
            positive, assigned, target, pos_iou, max_iou, hit, crack, ciou, *probs = row
            ref = int(assigned) if positive else int(crack) if hit else None
            cls = int(gt[ref, 0]) if ref is not None else None
            side, bucket, _ = geometry[ref] if ref is not None else (None, None, None)
            if positive:
                group = "other_positive"
                if bucket == "small" and cls in (0, 2):
                    group = "small_crack" if cls == 0 else "small_water"
            elif hit:
                group = "low_unassigned"
            else:
                group = "hard_background" if probs[0] >= low else "background"
            rows.append(dict(anchor=start+j, local=j, grid_y=j//width, grid_x=j%width,
                foreground=bool(positive), gt_id=ref, label=NAMES[cls] if cls is not None else "Background",
                size_960=side, bucket=bucket, group=group, target_score=target,
                confidence=probs[cls if cls is not None else 0], crack_conf=probs[0],
                spalling_conf=probs[1], water_conf=probs[2], max_iou=max_iou,
                iou=pos_iou if positive else ciou if hit else max_iou,
                low_crack=bool(hit), crack_gt=int(crack) if hit else None,
                crack_bucket=geometry[int(crack)][1] if hit else None, crack_iou=ciou))
        yield level, local, rows
        start = end
    if start != len(fg):
        raise RuntimeError("Native feature pyramid length mismatch")


@torch.inference_mode()
def extract(model, criterion, paths, size, args):
    groups = defaultdict(list)
    with feature_hooks(model.model[-1]) as features:
        for split, items in paths.items():
            for i, path in enumerate(items):
                if i % 10 == 0 or i + 1 == len(items):
                    print("Extract", size, split, i+1, "/", len(items), path.name, flush=True)
                f = da.frame(path, size, i)
                x, batch = da.make_batch([f], args.device)
                raw = model(x)[1]
                for branch in da.BRANCHES:
                    observed = da.probe(getattr(criterion, branch), raw[branch], batch)
                    rng = np.random.default_rng([args.seed, int(split == "train"), i])
                    points = sample_points(observed, f, size, rng, args.background, args.low)
                    for k, (level, local, rows) in enumerate(points):
                        neck, cls = features["neck"][k], features[branch, level]
                        if neck.shape[-2:] != cls.shape[-2:] or neck.shape[-2:] != (size//(4 << k),)*2:
                            raise RuntimeError("Unexpected feature shape")
                        for row in rows:
                            row.update(image_id=str(path), split=split)
                        groups[branch, level].append((rows, vectors(neck, local), vectors(cls, local)))
                    del observed, neck, cls
                features.clear()
                del raw, x, batch
    return groups


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", nargs=2, action="append", metavar=("LABEL", "PATH"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--imgsz", type=int, nargs="+", default=[960, 1536])
    p.add_argument("--train-limit", type=int, default=64)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--background", type=int, default=16, help="Per image, branch, level and background stratum")
    p.add_argument("--low", type=float, default=.01, help="Crack confidence cutoff")
    p.add_argument("--train-data", type=Path, default=Path("data/derived/yolo/original/data.yaml"))
    p.add_argument("--data", type=Path, default=da.sweep.AUGMENTED_DATA_YAML)
    p.add_argument("--output", type=Path, default=Path("outputs/yolo/analysis/cls_features"))
    args = p.parse_args(argv)
    args.checkpoint = args.checkpoint or [(n, da.sweep.DEFAULT_MODELS_ROOT/n/"weights/best.pt") for n in DEFAULTS]
    if (args.train_limit < 1 or min(args.val_limit, args.background, args.seed) < 0 or not 0 < args.low < 1
            or any(s < 32 or s % 32 for s in args.imgsz) or len(set(args.imgsz)) != len(args.imgsz)
            or len({n for n, _ in args.checkpoint}) != len(args.checkpoint)):
        p.error("Invalid limits, seed, threshold, resolutions or checkpoint labels")
    return args


def main(argv=None):
    args = parse(argv)
    print("Initializing frozen probes", da.ultralytics.__version__, args.device, flush=True)
    if da.ultralytics.__version__ != "8.4.101":
        raise RuntimeError("Requires Ultralytics 8.4.101")
    paths = da.split_paths(args)
    if not paths["val"] or not paths["train"]:
        raise ValueError("Need nonempty training and validation splits")
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=args.output, prefix="probe-"))
    print("Output", out, flush=True)
    for folder in ("plots", "features"):
        (out / folder).mkdir()
    settings = dict(args=vars(args), paths=paths, torch=torch.__version__, sklearn=sklearn.__version__,
        ultralytics=da.ultralytics.__version__, checkpoints=[], geometry="FP32 eval square LetterBox batch=1",
        background="unassigned, valid grid center outside all GT, max IoU < .1, uniform without replacement per stratum",
        hard="crack_conf >= low", low="IoU >= .5 with Crack and crack_conf < low, best-IoU Crack GT",
        fit="training positives and sampled background only, balanced logistic C=1, decision .5",
        distance="train-standardized Euclidean and cosine, up to 512 per label", pr_auc="trapezoidal PR")
    tables = defaultdict(list)
    with (out/"sample_metadata.csv").open("w", newline="", encoding="utf8") as file, threadpool_limits(1):
        writer = None
        for index, (name, path) in enumerate(args.checkpoint):
            path = da.sweep.resolve_path(Path(path))
            print("Loading", name, path, flush=True)
            wrapper = da.load_yolo(path)
            model = wrapper.model.float().to(args.device).eval()
            if not model.model[-1].end2end or model.stride.tolist() != [4, 8, 16, 32] or tuple(model.names.values()) != NAMES:
                raise ValueError("Expected three-class P2 end-to-end checkpoint in dataset order")
            options = model.args if isinstance(model.args, dict) else vars(model.args)
            with da.patch.object(model, "args", SimpleNamespace(**{**da.DEFAULT_CFG_DICT, **options})):
                criterion = da.E2ELoss(model)
            settings["checkpoints"].append(dict(label=name, path=str(path), sha256=da.sweep.sha256(path),
                epoch=wrapper.ckpt.get("epoch"), training_size=wrapper.ckpt.get("train_args", {}).get("imgsz")))
            da.sweep.write_json(out/"settings.json", json.loads(json.dumps(settings, default=str)))
            for size in args.imgsz:
                groups = extract(model, criterion, paths, size, args)
                for (branch, level), chunks in groups.items():
                    print("Statistics", name, size, branch, level, flush=True)
                    rows = [r for chunk, _, _ in chunks for r in chunk]
                    tag = dict(model=name, imgsz=size, branch=branch, level=level)
                    stem = f"m{index}_{size}_{branch}_{level}"
                    relative = f"features/{stem}.npz"
                    arrays = {key: np.concatenate([c[i] for c in chunks]) for i, key in enumerate(("neck", "cls"), 1)}
                    np.savez_compressed(out/relative, **arrays)
                    for j, row in enumerate(rows):
                        sample = dict(**tag, file=relative, row=j, **row)
                        if writer is None:
                            writer = csv.DictWriter(file, tuple(sample))
                            writer.writeheader()
                        writer.writerow(sample)
                    cls_probe.analyze(rows, arrays, tag, tables, out/"plots"/f"{stem}.png", args.seed)
                del groups, chunks, arrays, rows
            del wrapper, model, criterion
            if str(args.device).startswith("cuda"):
                torch.cuda.empty_cache()
        if writer is None:
            csv.writer(file).writerow(("model imgsz branch level file row anchor local grid_y grid_x foreground "
                "gt_id label size_960 bucket group target_score confidence crack_conf spalling_conf water_conf "
                "max_iou iou low_crack crack_gt crack_bucket crack_iou image_id split").split())
    cls_probe.finish(out, tables)
    print("Results", out, flush=True)
    return out


if __name__ == "__main__":
    main()
