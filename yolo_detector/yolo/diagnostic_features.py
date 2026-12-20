"""Scoped observation of real YOLO lateral features and sampling calls."""

from contextlib import ExitStack, contextmanager
from itertools import combinations
from unittest.mock import patch

import cv2
import numpy as np
import torch.nn.functional as F

from yolo_detector.yolo.lfp import LFP
from yolo_detector.yolo.yolo.sfs import ROUTER_TYPES, ResidualSnakeSFS, SnakeSFS


def linear_cka(x, y):
    if not len(x):
        return None
    x, y = (v.double() - v.double().mean(0) for v in (x, y))
    denom = (x.T @ x).norm() * (y.T @ y).norm()
    return float((x.T @ y).square().sum() / denom) if denom else None


def samplers(model):
    return {
        f"L{i}": m for i, layer in enumerate(model.model) for m in layer.modules() if isinstance(m, SnakeSFS)
    }


@contextmanager
def suppress_head(module, head):
    """Zero one routed channel group immediately before shared projection."""
    if not 0 <= head < module.n_heads:
        raise ValueError(head)

    def mask(projection, inputs):
        channels = inputs[0].clone()
        channels.chunk(module.n_heads, -1)[head].zero_()
        return (channels,)

    with module.output_proj.register_forward_pre_hook(mask):
        yield


def watch_sampling(stack, module, key, frames, maps, points):
    route, offsets = module._route, module.offsets_in_key_pixels
    state = {}

    def begin(layer, args):
        kv, query = args[0]
        h, w = query.shape[-2:]
        state.update(start=0, queries=[], scale=(kv.shape[-1], kv.shape[-2]))
        for frame in frames:
            # nearest query cell to a crack, another GT, or the image center
            gt = frame["gt"]
            x, y = (0.5, 0.5)
            if len(gt):
                target = min(gt, key=lambda t: (t[0] != 0, (t[3] - t[1]) * (t[4] - t[2])))
                x, y = (target[1:3] + target[3:5]) / (2 * len(frame["image"]))
            u, v = min(w - 1, int(x * w)), min(h - 1, int(y * h))
            state["queries"].append((v * w + u, ((u + 0.5) / w, (v + 0.5) / h)))

    def observe_offsets(query, dtype):
        result = offsets(query, dtype)
        start = state["start"]
        for b, (index, center) in enumerate(state["queries"]):
            if start <= index < start + query.shape[1]:
                xy = result[b, index - start].detach().cpu().numpy()
                xy = xy / np.asarray(state["scale"]) + center
                points.append((b, key, module.snake_heads, center, xy))
        state["start"] += query.shape[1]
        return result

    def observe_route(pooled, query):
        h, w = query.shape[-2:]
        maps[key + "_heads"] = (
            pooled.detach().transpose(1, 2).reshape(len(frames), module.n_heads, -1, h, w).cpu()
        )
        return route(pooled, query)

    stack.enter_context(module.register_forward_pre_hook(begin))
    stack.enter_context(patch.object(module, "offsets_in_key_pixels", observe_offsets))
    stack.enter_context(patch.object(module, "_route", observe_route))


@contextmanager
def capture(model, frames):
    maps, points = {}, []

    def save(name):
        def observe(layer, inputs, output):
            maps[name] = output.detach().cpu()

        return observe

    def residual(layer, inputs, output):
        maps["base"] = inputs[0][2].detach().cpu()
        maps["residual_fusion"] = output.detach().cpu()

    def detect(layer, args):
        for stride, feature in zip(layer.stride.tolist(), args[0], strict=True):
            maps[f"detect_P{int(np.log2(stride))}"] = feature.detach().cpu()

    with ExitStack() as stack:
        for i, layer in enumerate(model.model):
            if i in (2, 4):
                stack.enter_context(layer.register_forward_hook(save(f"backbone_P{2 if i == 2 else 3}")))
            if isinstance(layer, LFP):
                level = {2: 2, 4: 3, 6: 4, 10: 5}[layer.f]
                stack.enter_context(layer.register_forward_hook(save(f"lfp_P{level}")))
            if isinstance(layer, ResidualSnakeSFS):
                stack.enter_context(layer.register_forward_hook(residual))
        stack.enter_context(model.model[-1].register_forward_pre_hook(detect))
        for key, module in samplers(model).items():
            watch_sampling(stack, module, key, frames, maps, points)
            if isinstance(getattr(module, "router", None), ROUTER_TYPES):
                stack.enter_context(module.router.register_forward_hook(save(key + "_router")))
        yield maps, points


def valid_mask(frame, shape):
    size = len(frame["image"])
    h, w = shape
    x, y = np.meshgrid((np.arange(w) + 0.5) * size / w, (np.arange(h) + 0.5) * size / h)
    left, t, r, b = frame["valid"]
    return (x >= left) & (x < r) & (y >= t) & (y < b)


def heatmap(frame, array, path, probability=False):
    if not probability:
        array = array / max(1e-12, float(array.max()))
    heat = cv2.applyColorMap((array.clip(0, 1) * 255).astype("uint8"), cv2.COLORMAP_VIRIDIS)
    image = frame["image"]
    heat = cv2.resize(heat, (len(image), len(image)))
    if not cv2.imwrite(str(path), cv2.addWeighted(image, 0.45, heat, 0.55, 0)):
        raise OSError(path)


def sampling_rows(frame, maps, points, b, tag, tables, directory, sample):
    for idx, key, split, center, xy in points:
        if idx != b:
            continue
        heads = maps[key + "_heads"][b]
        maps[key + "_snake"] = maps[key + "_heads"][:, :split].flatten(1, 2)
        if split < len(heads):
            maps[key + "_spiral"] = maps[key + "_heads"][:, split:].flatten(1, 2)
        if not sample:
            continue
        valid = valid_mask(frame, heads.shape[-2:])
        power = heads.square().mean(1).sqrt()[:, valid].double()
        power -= power.mean(1, keepdim=True)
        norms = power.norm(dim=1)
        for a, c in combinations(range(len(heads)), 2):
            denom = norms[a] * norms[c]
            tables["head_correlation"].append(
                dict(
                    **tag,
                    layer=key,
                    a=a,
                    b=c,
                    pearson=float(power[a].dot(power[c]) / denom) if denom else None,
                )
            )
        size = len(frame["image"])
        cx, cy = np.asarray(center) * size
        zoom = 105 / max(1.0, float(np.abs((xy - center) * size).max()))
        panels = []
        for head, path in enumerate(xy):
            kind = "snake" if head < split else "spiral"
            # Warp the actual image crop into the same local coordinates as the points.
            transform = np.array([[zoom, 0, 120 - zoom * (cx - 0.5)], [0, zoom, 120 - zoom * (cy - 0.5)]])
            panel = cv2.warpAffine(frame["image"], transform, (240, 240), borderValue=(35, 35, 35))
            panel = (panel * 0.55).astype(np.uint8)
            cv2.circle(panel, (120, 120), 4, (255, 255, 255), 1)
            for point, (x, y) in enumerate(path * size):
                tables["coordinates"].append(
                    dict(
                        **tag,
                        layer=key,
                        head=head,
                        kind=kind,
                        point=point,
                        query_x=cx,
                        query_y=cy,
                        x=x,
                        y=y,
                        inside=bool(0 <= x < size and 0 <= y < size),
                    )
                )
                px = tuple(np.rint(((x - cx) * zoom, (y - cy) * zoom)).astype(int) + 120)
                cv2.circle(panel, px, 4, (0, 230, 255), -1)
                cv2.putText(panel, str(point), px, 0, 0.4, (50, 240, 80))
            cv2.putText(panel, f"{head} {kind}", (8, 20), 0, 0.5, (255, 255, 255))
            panels.append(panel)
        if directory:
            cv2.imwrite(
                str(directory / f"{key}_paths.png"), np.vstack([np.hstack(panels[:4]), np.hstack(panels[4:])])
            )


def feature_rows(frame, maps, b, tag, tables, directory, descriptors, features):
    for name, batch in maps.items():
        if name.endswith("_heads"):
            continue
        value = batch[b].float()
        valid = valid_mask(frame, value.shape[-2:])
        if not valid.any():
            continue
        if name.endswith("_router"):
            for i, branch in enumerate(("snake", "spiral")):
                w = value[i].numpy()
                v = w[valid]
                tables["router"].append(
                    dict(
                        **tag,
                        layer=name,
                        branch=branch,
                        mean=float(v.mean()),
                        std=float(v.std()),
                        histogram=np.histogram(v, bins=20, range=(0, 1))[0].tolist(),
                    )
                )
                if directory:
                    heatmap(frame, w, directory / f"{name}_{branch}.png", True)
        if not features:
            continue
        energy = value.square().mean(0).numpy()
        fraction = cv2.resize(frame["foreground"], energy.shape[::-1], interpolation=cv2.INTER_AREA)
        fg, bg = fraction * valid, (1 - fraction) * valid
        a = float((energy * fg).sum() / fg.sum()) if fg.sum() else None
        z = float((energy * bg).sum() / bg.sum()) if bg.sum() else None
        tables["features"].append(
            dict(
                **tag,
                layer=name,
                channels=len(value),
                height=energy.shape[0],
                width=energy.shape[1],
                foreground=a,
                background=z,
                ratio=a / z if a is not None and z else None,
            )
        )
        if directory and not name.endswith("_router"):
            heatmap(frame, energy, directory / f"{name}.png")
        grid = F.adaptive_avg_pool2d(value, (16, 16))[:, valid_mask(frame, (16, 16))].T
        for (other, stage), previous in descriptors.items():
            if stage == name or (
                other == tag["model"]
                and (stage, name)
                in (
                    ("backbone_P2", "backbone_P3"),
                    ("backbone_P2", "lfp_P2"),
                    ("backbone_P3", "lfp_P3"),
                    ("base", "residual_fusion"),
                )
            ):
                tables["cka"].append(
                    dict(
                        **tag,
                        layer=name,
                        reference=other,
                        reference_layer=stage,
                        cka=linear_cka(grid, previous),
                    )
                )
        descriptors[tag["model"], name] = grid
    if features and "base" in maps:
        base = maps["base"][b]
        delta = maps["residual_fusion"][b] - base
        tables["residual"].append(
            dict(
                **tag, contribution=float(delta.square().mean().sqrt() / (base.square().mean().sqrt() + 1e-8))
            )
        )
