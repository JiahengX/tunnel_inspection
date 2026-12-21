"""Scoped observation of real YOLO lateral features and sampling calls."""

from contextlib import ExitStack, contextmanager
from itertools import combinations
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from yolo_detector.yolo.diagnostic_regions import REGIONS, fractions, queries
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
        _, query = args[0]
        h, w = query.shape[-2:]
        state.update(start=0, queries=[], scale=np.asarray(layer.head_key_sizes(args[0]))[:, None, :])
        for b, frame in enumerate(frames):
            if frame["sampling"]:
                for index, center, region, zone in queries(frame, h, w):
                    state["queries"].append((b, index, center, region, zone))

    def observe_offsets(query, dtype):
        result = offsets(query, dtype)
        start = state["start"]
        selected = [q for q in state["queries"] if start <= q[1] < start + query.shape[1]]
        if selected:
            values = result[[q[0] for q in selected], [q[1] - start for q in selected]].detach().cpu().numpy()
            for (b, index, center, region, zone), xy in zip(selected, values):
                points.append((b, key, index, center, region, zone, xy / state["scale"] + center))
        state["start"] += query.shape[1]
        return result

    def observe_route(pooled, query):
        h, w = query.shape[-2:]
        maps[key + "_heads"] = (
            pooled.detach().transpose(1, 2).reshape(len(frames), module.n_heads, -1, h, w).cpu()
        )
        split = module.snake_heads
        heads = maps[key + "_heads"]
        maps[key + "_snake"] = heads[:, :split].flatten(1, 2)
        if split < module.n_heads:
            maps[key + "_spiral"] = heads[:, split:].flatten(1, 2)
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
    return fractions(frame, tuple(shape)).sum(0) > 0.5


def canonical_stage(name):
    # The same P2 fusion can have different layer indices with/without LFP.
    return name.split("_", 1)[1] if name.startswith("L") else name


def heatmap(image, array, path, maximum):
    heat = cv2.applyColorMap(
        (np.clip(array / max(1e-30, maximum), 0, 1) * 255).astype("uint8"), cv2.COLORMAP_VIRIDIS
    )
    heat = cv2.resize(heat, (len(image), len(image)))
    overlay = cv2.addWeighted(image, 0.45, heat, 0.55, 0)
    cv2.putText(overlay, f"0 .. {maximum:.5g}", (5, 19), 0, 0.5, (255, 255, 255))
    if not cv2.imwrite(str(path), overlay):
        raise OSError(path)


def stage_heatmap(frame, array, valid, directory, name, tag, tables):
    maximum = float(array[valid].max())
    display = np.where(valid, array, 0)
    np.save(directory / f"{name}.npy", display)
    if not (directory / "input.png").exists():
        if not cv2.imwrite(str(directory / "input.png"), frame["image"]):
            raise OSError(directory)
    tables["scales"].append(
        dict(**tag, layer=name, stage=canonical_stage(name), resolution=array.shape[0], maximum=maximum)
    )
    heatmap(frame["image"], display, directory / f"{name}.png", maximum)


def render_shared(out, tables):
    # Temporary raw maps exist only for the selected visual examples.
    groups = {}
    for r in tables.get("scales", []):
        key = (r["index"], r["stage"], r["resolution"])
        groups[key] = max(groups.get(key, 0), r["maximum"])
    for r in tables.get("scales", []):
        directory = out / r["model"] / str(r["index"])
        file = directory / (r["layer"] + ".npy")
        image = cv2.imread(str(directory / "input.png"))
        maximum = groups[r["index"], r["stage"], r["resolution"]]
        r["shared_maximum"] = maximum
        heatmap(image, np.load(file), directory / (r["layer"] + "_shared.png"), maximum)
        file.unlink()
    for file in out.glob("*/*/input.png"):
        file.unlink()


def head_stats(heads, valid, tag, tables):
    if not valid.any():
        return
    raw = heads[:, :, valid].double().transpose(1, 2)
    power = raw.square().mean(2).sqrt()
    power -= power.mean(1, keepdim=True)
    norms = power.norm(dim=1)
    flat = raw.flatten(1)
    gram = flat @ flat.T
    centered = raw - raw.mean(1, keepdim=True)
    flattened = centered.transpose(0, 1).flatten(1)
    cov = (flattened.T @ flattened).view(len(heads), raw.shape[-1], len(heads), raw.shape[-1])
    cross = cov.square().sum((1, 3))
    # The small H×H Gram matrix gives the joint head spectrum without a
    # second factorization of the full heads × (positions·channels) matrix.
    spectra = list(torch.linalg.svdvals(raw))
    spectra.append(torch.linalg.eigvalsh(gram).clamp_min(0).sqrt())
    for i, s in enumerate(spectra):
        prob = s / s.sum().clamp_min(1e-30)
        rank = (-torch.special.xlogy(prob, prob).sum()).exp().item() if s.sum() else 0.0
        tables["head_rank"].append(dict(**tag, head=i if i < len(heads) else "joint", effective_rank=rank))
    for a, c in combinations(range(len(heads)), 2):
        denom = norms[a] * norms[c]
        scale = (gram[a, a] * gram[c, c]).sqrt()
        cka_scale = (cross[a, a] * cross[c, c]).sqrt()
        tables["head_correlation"].append(
            dict(
                **tag,
                a=a,
                b=c,
                pearson=float(power[a].dot(power[c]) / denom) if denom else None,
                cosine=float(gram[a, c] / scale) if scale else None,
                cka=float(cross[a, c] / cka_scale) if cka_scale else None,
            )
        )


def sampling_rows(frame, maps, points, b, tag, tables, directory, sample):
    if not sample:
        return
    for name, batch in maps.items():
        if name.endswith("_heads"):
            head_stats(batch[b], valid_mask(frame, batch.shape[-2:]), dict(**tag, layer=name[:-6]), tables)
    size = len(frame["image"])
    summaries = {}
    drawn = set()
    for idx, key, query, center, region, zone, xy in points:
        if idx != b:
            continue
        split = maps[key + "_snake"].shape[1] // maps[key + "_heads"].shape[2]
        cx, cy = np.asarray(center) * size
        zoom = 105 / max(1.0, float(np.abs((xy - center) * size).max()))
        panels = []
        draw = directory and (key, zone) not in drawn
        for head, path in enumerate(xy):
            kind = "snake" if head < split else "spiral"
            summary = summaries.setdefault((key, region, zone, kind, head), np.zeros(8))
            if draw:
                transform = np.array([[zoom, 0, 120 - zoom * (cx - 0.5)], [0, zoom, 120 - zoom * (cy - 0.5)]])
                panel = cv2.warpAffine(frame["image"], transform, (240, 240))
                panel = (panel * 0.55).astype(np.uint8)
                cv2.circle(panel, (120, 120), 4, (255, 255, 255), 1)
            for point, (x, y) in enumerate(path * size):
                inside = bool(0 <= x < size and 0 <= y < size)
                label = int(frame["mask"][int(y), int(x)]) if inside else -1
                valid = 0 <= label < 4
                target = REGIONS[label] if valid else ("excluded" if inside else "outside")
                distance = float(np.hypot(x - cx, y - cy))
                left, top, right, bottom = frame["valid"]
                padding = inside and not (left <= x < right and top <= y < bottom)
                summary += (
                    1,
                    valid,
                    valid and label > 0,
                    target == region,
                    distance,
                    not inside,
                    label == 255,
                    padding,
                )
                if directory:
                    tables["coordinates"].append(
                        dict(
                            **tag,
                            layer=key,
                            query=query,
                            region=region,
                            zone=zone,
                            head=head,
                            kind=kind,
                            point=point,
                            query_x=cx,
                            query_y=cy,
                            x=x,
                            y=y,
                            inside=inside,
                            target=target,
                            distance_px=distance,
                        )
                    )
                if draw:
                    px = tuple(np.rint(((x - cx) * zoom, (y - cy) * zoom)).astype(int) + 120)
                    cv2.circle(panel, px, 4, (0, 230, 255), -1)
                    cv2.putText(panel, str(point), px, 0, 0.4, (50, 240, 80))
            if draw:
                cv2.putText(panel, f"{head} {kind} {zone}", (8, 20), 0, 0.5, (255, 255, 255))
                panels.append(panel)
        if draw:
            drawn.add((key, zone))
            cv2.imwrite(
                str(directory / f"{key}_{zone}_paths.png"),
                np.vstack([np.hstack(panels[:4]), np.hstack(panels[4:])]),
            )
    for (key, region, zone, kind, head), values in summaries.items():
        n, valid, hits, same, distance, outside, ignored, padding = values
        tables["sampling"].append(
            dict(
                **tag,
                layer=key,
                region=region,
                zone=zone,
                kind=kind,
                head=head,
                points=int(n),
                valid=int(valid),
                excluded=int(ignored),
                outside=int(outside),
                mask_hit_rate=hits / valid if valid else None,
                same_region_rate=same / valid if valid else None,
                mean_distance_px=distance / n,
                outside_rate=outside / n,
                padding=int(padding),
                outside_image_rate=(outside + padding) / n,
            )
        )


def feature_rows(frame, maps, b, tag, tables, directory, descriptors, features):
    for name, batch in maps.items():
        if name.endswith("_heads"):
            continue
        value = batch[b].float()
        valid = valid_mask(frame, value.shape[-2:])
        if not valid.any():
            valid = fractions(frame, value.shape[-2:]).sum(0) > 0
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
                    heatmap(frame["image"], w, directory / f"{name}_{branch}.png", 1.0)
                    stage_heatmap(frame, w, valid, directory, f"{name}_{branch}_relative", tag, tables)
        if not features:
            continue
        energy = value.square().mean(0).numpy()
        weights = fractions(frame, energy.shape)
        means = [float((energy * part).sum() / part.sum()) if part.sum() else None for part in weights]
        fg = weights[1:].sum(0)
        a = float((energy * fg).sum() / fg.sum()) if fg.sum() else None
        z = means[0]
        tables["features"].append(
            dict(
                **tag,
                layer=name,
                channels=len(value),
                height=energy.shape[0],
                width=energy.shape[1],
                foreground=a,
                background=z,
                crack=means[1],
                spalling=means[2],
                water_stain=means[3],
                ratio=a / z if a is not None and z else None,
            )
        )
        if directory:
            stage_heatmap(frame, energy, valid, directory, name, tag, tables)
        grid = F.adaptive_avg_pool2d(value, (16, 16))[:, valid_mask(frame, (16, 16))].T
        for (other, stage, height), previous in descriptors.items():
            if (
                other != tag["model"]
                and canonical_stage(stage) == canonical_stage(name)
                and height == energy.shape[0]
            ) or (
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
        descriptors[tag["model"], name, energy.shape[0]] = grid
    if features and "base" in maps:
        base = maps["base"][b]
        delta = maps["residual_fusion"][b] - base
        tables["residual"].append(
            dict(
                **tag, contribution=float(delta.square().mean().sqrt() / (base.square().mean().sqrt() + 1e-8))
            )
        )
