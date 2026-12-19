"""Inference-only interventions at the post-softmax gate."""
from contextlib import contextmanager

import torch

from yolo_detector.yolo.router_stats import RouterStats
from yolo_detector.yolo.yolo.sfs import ResidualDynamicMixedSFS

MODES = ("dynamic", "fixed_equal", "fixed_mean", "image_mean", "spatial_shuffle",
         "snake_only", "spiral_only", "no_residual")


def reroute(gates, mode, mean=None, generator=None):
    if mode in ("dynamic", "no_residual"):
        return gates
    if mode == "image_mean":
        return gates.mean((2, 3), keepdim=True).expand_as(gates)
    if mode == "spatial_shuffle":
        flat = gates.flatten(2)
        perm = torch.stack([torch.randperm(flat.size(2), generator=generator) for _ in flat])
        return flat.gather(2, perm.to(flat.device)[:, None].expand_as(flat)).view_as(gates)
    pair = {"fixed_equal": (.5, .5), "snake_only": (1, 0), "spiral_only": (0, 1), "fixed_mean": mean}[mode]
    return gates.new_tensor(pair).view(1, 2, 1, 1).expand_as(gates)


@contextmanager
def intervention(wrapper, mode, mean, seed):
    stats = RouterStats()
    if mode is None:
        yield stats
        return
    layer = wrapper.model.model[23]
    if not isinstance(layer, ResidualDynamicMixedSFS) or layer.snake_sfs.snake_heads != 6:
        raise ValueError("Router ablation requires the L23 6S2P checkpoint")
    rng = torch.Generator().manual_seed(seed)
    alpha = layer.alpha.detach().clone()

    def route(module, inputs, gates):
        if mode == "dynamic":
            stats.update(gates.movedim(1, -1))
        return reroute(gates, mode, mean, rng)

    handles = []

    def attach(validator):
        if not handles:  # validation batches only, after backend warmup
            handles.append(layer.snake_sfs.router.register_forward_hook(route))

    wrapper.add_callback("on_val_batch_start", attach)
    try:
        if mode == "no_residual":
            with torch.no_grad():
                layer.alpha.zero_()
        yield stats
        if not handles:
            raise RuntimeError("Validator did not start")
    finally:
        wrapper.callbacks["on_val_batch_start"].remove(attach)
        for handle in handles:
            handle.remove()
        if mode == "no_residual":
            with torch.no_grad():
                layer.alpha.copy_(alpha)
