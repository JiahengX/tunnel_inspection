"""Layer statistics and frozen-model class attribution for YOLO26."""

from collections import defaultdict
from contextlib import ExitStack
from itertools import combinations
from types import SimpleNamespace

import torch
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.utils.loss import E2ELoss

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


@torch.enable_grad()
def class_gradients(model, images, batch):
    """Use native loss derivatives as VJP seeds. Never reassign GT on a class subset."""
    if model.training:
        raise ValueError("Expected eval mode")
    with ExitStack() as stack:
        original = model.args
        if isinstance(original, dict):
            model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, **original})
            stack.callback(setattr, model, "args", original)
        groups = {}
        for name, tensors in layers(model):
            groups[name] = [p for key, p in tensors if ".dfl" not in "." + key]
            for p in groups[name]:
                if not p.requires_grad:
                    stack.callback(p.requires_grad_, False)
                    p.requires_grad_(True)
        params = [p for group in groups.values() for p in group]
        criterion = E2ELoss(model)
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
        gradients = {}
        for index, label in enumerate((*CLASS_NAMES, "total")):
            seeds = []
            for j, output in enumerate(outputs):
                grad = derivatives[j]
                if grad is None:
                    grad = torch.zeros_like(output)
                if label != "total":
                    if j % 2:
                        mask = assignments[branches[j // 2]][:, None, :] == index
                    else:
                        mask = torch.arange(len(CLASS_NAMES), device=grad.device)[None, :, None] == index
                    grad = grad * mask
                seeds.append(grad)
            if label == "total":
                result = iter(torch.autograd.grad(loss.sum(), params, allow_unused=True))
            else:
                result = iter(
                    torch.autograd.grad(
                        outputs, params, grad_outputs=seeds, retain_graph=True, allow_unused=True
                    )
                )
            gradients[label] = {}
            for name, group in groups.items():
                if group:
                    vectors = []
                    for p in group:
                        g = next(result)
                        vectors.append(torch.zeros_like(p, device="cpu") if g is None else g.detach().cpu())
                    gradients[label][name] = torch.cat([g.flatten() for g in vectors])
        counts = {key: [int((a == i).sum()) for i in range(3)] for key, a in assignments.items()}
        return gradients, counts, loss.detach().cpu().tolist()


def gradient_rows(model, images, batch, tag, tables):
    gradients, counts, losses = class_gradients(model, images, batch)
    tables["loss"].append(dict(**tag, box=losses[0], classification=losses[1], dfl=losses[2], **counts))
    for name in gradients["total"]:
        for label, group in gradients.items():
            g = group[name]
            tables["gradients"].append(
                dict(
                    **tag,
                    module=name,
                    group=label,
                    norm=g.norm().item(),
                    rms=g.square().mean().sqrt().item(),
                    zero_ratio=(g == 0).float().mean().item(),
                )
            )
        if name.endswith("_Detect"):
            continue
        for a, b in combinations(CLASS_NAMES, 2):
            x, y = gradients[a][name].double(), gradients[b][name].double()
            denom = x.norm() * y.norm()
            tables["gradient_cosine"].append(
                dict(**tag, module=name, first=a, second=b, cosine=float(x.dot(y) / denom) if denom else None)
            )
