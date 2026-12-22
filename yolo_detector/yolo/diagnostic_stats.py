"""Layer statistics and frozen-model class attribution for YOLO26."""

from collections import defaultdict
from contextlib import ExitStack
from itertools import combinations
from types import SimpleNamespace

import torch
import ultralytics
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.utils.loss import E2ELoss
from yolo_detector.yolo.crack_loss import criterion_for

from yolo_detector.dataset_config import CLASS_NAMES
from yolo_detector.yolo.yolo.sfs import ResidualSnakeSFS, SnakeSFS


def layers(model):
    for i, layer in enumerate(model.model):
        name = f"L{i}_{type(layer).__name__}"
        groups = defaultdict(list)
        for key, param in layer.named_parameters():
            group = name
            if isinstance(layer, (ResidualSnakeSFS, SnakeSFS)):
                # Separate router and trajectory parameters from shared projections.
                part = key.removeprefix("snake_sfs.").split(".")[0]
                group += "." + (
                    part
                    if part in {"alpha", "proj", "router", "step_offsets", "shared_offsets_residual"}
                    else "shared"
                )
            groups[group].append((key, param))
        yield from groups.items()


def parameters(model, tag, tables):
    for name, tensors in layers(model):
        values = torch.cat([p.detach().float().cpu().flatten() for _, p in tensors])
        counts, edges = torch.histogram(values, bins=40)
        tables["parameters"].append(
            dict(
                **tag,
                module=name,
                parameters=values.numel(),
                weight_norm=values.norm().item(),
                mean=values.mean().item(),
                std=values.std(correction=0).item(),
                minimum=values.min().item(),
                maximum=values.max().item(),
            )
        )
        for left, right, count in zip(edges, edges[1:], counts):
            tables["weight_histogram"].append(
                dict(**tag, module=name, left=float(left), right=float(right), count=int(count))
            )
        for key, p in tensors:
            if p.ndim < 2:
                continue
            s = torch.linalg.svdvals(p.detach().float().cpu().flatten(1))
            prob = s / s.sum().clamp_min(1e-30)
            rank = (-torch.special.xlogy(prob, prob).sum()).exp().item() if s.sum() else 0.0
            tables["svd"].append(
                dict(**tag, module=name, tensor=key, effective_rank=rank, singular_values=s.tolist())
            )


def schedule(model, ckpt, resolved=None):
    """Recover weights used DURING the zero-based saved epoch, before its end update."""
    saved = ckpt.get("train_args") or {}
    resolved = resolved or {}
    args = {**resolved.get("train", {}), **resolved.get("ultralytics_args", {}), **saved}
    epoch = ckpt.get("epoch")
    epochs = args.get("epochs")
    version = ckpt.get("version")
    reason = None
    if version != ultralytics.__version__:
        reason = "missing or different Ultralytics version"
    elif not isinstance(epoch, int) or epoch < 0:
        reason = "missing or stripped epoch"
    elif not isinstance(epochs, int) or epoch >= epochs or args.get("time"):
        reason = "missing or ambiguous schedule length"
    elif not hasattr(E2ELoss, "update"):
        reason = "unsupported native loss scheduler"
    hyp = {k: args[k] for k in ("epochs", "cls", "box", "dfl") if args.get(k) is not None}
    with ExitStack() as stack:
        original = model.args
        stack.callback(setattr, model, "args", original)
        model.args = SimpleNamespace(
            **{**DEFAULT_CFG_DICT, **(original if isinstance(original, dict) else vars(original)), **hyp}
        )
        criterion = E2ELoss(model)
        if reason is None:
            for _ in range(epoch):
                criterion.update()
        gains = {key: getattr(model.args, key) for key in ("cls", "box", "dfl")}
    return dict(
        epoch=epoch,
        epochs=epochs,
        checkpoint_version=version,
        runtime_version=ultralytics.__version__,
        status="native_epoch_replay" if reason is None else "initial_probe_only",
        reason=reason,
        o2m=criterion.o2m,
        o2o=criterion.o2o,
        gains=gains,
        gradient_source="recomputed_val",
        historical_training_gradients="unavailable",
    )


@torch.enable_grad()
def class_gradients(model, images, batch, policy=None):
    """Use native loss derivatives as VJP seeds. Never reassign GT on a class subset."""
    if model.training:
        raise ValueError("Expected eval mode")
    with ExitStack() as stack:
        original = model.args
        args = original if isinstance(original, dict) else vars(original)
        model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, **args, **(policy["gains"] if policy else {})})
        stack.callback(setattr, model, "args", original)
        groups = {}
        for name, tensors in layers(model):
            groups[name] = [p for key, p in tensors if ".dfl" not in "." + key]
            for p in groups[name]:
                if not p.requires_grad:
                    stack.callback(p.requires_grad_, False)
                    p.requires_grad_(True)
        params = [p for group in groups.values() for p in group]
        criterion = criterion_for(model)
        if policy:
            criterion.o2m, criterion.o2o = policy["o2m"], policy["o2o"]
        assignments = {}

        def capture(key):
            def save(module, inputs, output):
                labels, _, _, foreground, _ = output
                assignments[key] = torch.where(foreground.bool(), labels.long(), -1)

            return save

        branches = ("one2many", "one2one")
        for key in branches:
            stack.enter_context(getattr(criterion, key).assigner.register_forward_hook(capture(key)))
        raw = model(images)[1]
        loss, _ = criterion(raw, batch)
        outputs = [raw[k][field] for k in branches for field in ("scores", "boxes")]
        derivatives = torch.autograd.grad(loss.sum(), outputs, retain_graph=True, allow_unused=True)

        def vectors(result):
            it = iter(result)
            grouped = {}
            for name, group in groups.items():
                if group:
                    values = []
                    for p in group:
                        grad = next(it)
                        values.append(
                            torch.zeros_like(p, device="cpu") if grad is None else grad.detach().cpu()
                        )
                    grouped[name] = torch.cat([g.flatten() for g in values])
            return grouped

        gradients = {}
        for index, label in enumerate(CLASS_NAMES):
            pieces = {}
            # Decompose BCE into the assigned channel, other channels on foreground
            # anchors, and all channels on background. Regression is positive-only.
            for component in ("positive", "other_foreground", "background", "regression"):
                seeds = []
                for j, output in enumerate(outputs):
                    grad = derivatives[j]
                    if grad is None or (j % 2 == 1) != (component == "regression"):
                        seeds.append(torch.zeros_like(output))
                        continue
                    assigned = assignments[branches[j // 2]][:, None, :]
                    if j % 2:
                        mask = assigned == index
                    else:
                        mask = {
                            "positive": assigned == index,
                            "other_foreground": (assigned >= 0) & (assigned != index),
                            "background": assigned < 0,
                        }[component]
                        mask = mask & (
                            torch.arange(len(CLASS_NAMES), device=grad.device)[None, :, None] == index
                        )
                    seeds.append(grad * mask)
                pieces[component] = vectors(
                    torch.autograd.grad(
                        outputs, params, grad_outputs=seeds, retain_graph=True, allow_unused=True
                    )
                )
            pieces["classification"] = {
                name: sum(pieces[k][name] for k in ("positive", "other_foreground", "background"))
                for name in pieces["positive"]
            }
            gradients[label] = {
                name: g + pieces["regression"][name] for name, g in pieces["classification"].items()
            }
            for part, group in pieces.items():
                gradients[label + "/" + part] = group
        gradients["total"] = vectors(torch.autograd.grad(loss.sum(), params, allow_unused=True))
        counts = {key: [int((a == i).sum()) for i in range(3)] for key, a in assignments.items()}
        return gradients, counts, loss.detach().cpu().tolist()


def gradient_rows(model, images, batch, tag, tables, policy):
    gradients, counts, losses = class_gradients(model, images, batch, policy)
    tag = dict(**tag, source="recomputed_val", schedule=policy["status"])
    tables["loss"].append(
        dict(
            **tag,
            box=losses[0],
            classification=losses[1],
            dfl=losses[2],
            o2m=policy["o2m"],
            o2o=policy["o2o"],
            **counts,
        )
    )
    for name, tensors in layers(model):
        if name not in gradients["total"]:
            continue
        weight_norm = float(sum(p.detach().square().sum() for _, p in tensors).sqrt())
        for label, group in gradients.items():
            cls, _, part = label.partition("/")
            g = group[name]
            norm = g.norm().item()
            n = sum(sum(v) if cls == "total" else v[CLASS_NAMES.index(cls)] for v in counts.values())
            tables["gradients"].append(
                dict(
                    **tag,
                    module=name,
                    group=cls,
                    component=part or "combined",
                    positives=n,
                    norm=norm,
                    rms=g.square().mean().sqrt().item(),
                    norm_per_positive=norm / n if n and part in ("positive", "regression") else None,
                    relative_norm=norm / weight_norm if weight_norm else None,
                    zero_ratio=(g == 0).float().mean().item(),
                )
            )
        if name.endswith("_Detect"):
            continue
        for part in ("", "/classification", "/regression", "/positive", "/background"):
            for a, b in combinations(CLASS_NAMES, 2):
                x, y = gradients[a + part][name].double(), gradients[b + part][name].double()
                denom = x.norm() * y.norm()
                tables["gradient_cosine"].append(
                    dict(
                        **tag,
                        module=name,
                        component=part[1:] or "combined",
                        first=a,
                        second=b,
                        cosine=float(x.dot(y) / denom) if denom else None,
                    )
                )
