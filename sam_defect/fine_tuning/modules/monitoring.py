"""TensorBoard monitoring for adapter parameter updates."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter


@dataclass(frozen=True)
class AdapterUpdateStats:
    """Actual AdamW update statistics for trainable adapter parameters."""

    ratios: dict[str, float]
    update_norm_total: float
    weight_norm_total: float
    grad_norm_total: float


def _is_monitored_adapter_param(name: str, param: nn.Parameter, include_bias: bool) -> bool:
    if ".adapter." not in name or not param.requires_grad:
        return False
    return include_bias or param.ndim > 1


def _tag_from_param_name(name: str) -> str:
    tag = name.replace("sam.mask_decoder.transformer.", "")
    tag = tag.replace(".adapter.", "_adapter_")
    tag = tag.replace(".", "_")
    return re.sub(r"[^A-Za-z0-9_/.-]+", "_", tag)


def snapshot_adapter_params(
    module: nn.Module,
    include_bias: bool = False,
) -> dict[str, torch.Tensor]:
    """Clone trainable adapter parameters before optimizer.step()."""
    return {
        name: param.detach().clone()
        for name, param in module.named_parameters()
        if _is_monitored_adapter_param(name, param, include_bias)
    }


def compute_actual_update_stats(
    before: dict[str, torch.Tensor],
    module: nn.Module,
    include_bias: bool = False,
    eps: float = 1e-12,
) -> AdapterUpdateStats:
    """Compute actual parameter changes after AdamW has updated the adapters."""
    ratios: dict[str, float] = {}
    update_sq_total = 0.0
    weight_sq_total = 0.0
    grad_sq_total = 0.0

    for name, param in module.named_parameters():
        if not _is_monitored_adapter_param(name, param, include_bias) or name not in before:
            continue

        before_param = before[name].to(device=param.device, dtype=param.dtype)
        after_param = param.detach()
        update = after_param - before_param
        update_norm = torch.linalg.vector_norm(update.float())
        weight_norm = torch.linalg.vector_norm(before_param.float())
        ratio = update_norm / weight_norm.clamp_min(eps)
        ratios[_tag_from_param_name(name)] = float(ratio.item())

        update_sq_total += float(update_norm.item() ** 2)
        weight_sq_total += float(weight_norm.item() ** 2)
        if param.grad is not None:
            grad_norm = torch.linalg.vector_norm(param.grad.detach().float())
            grad_sq_total += float(grad_norm.item() ** 2)

    return AdapterUpdateStats(
        ratios=ratios,
        update_norm_total=update_sq_total**0.5,
        weight_norm_total=weight_sq_total**0.5,
        grad_norm_total=grad_sq_total**0.5,
    )


def log_adapter_update_stats(
    writer: SummaryWriter,
    stats: AdapterUpdateStats,
    global_step: int,
    eps: float = 1e-12,
) -> None:
    """Write adapter update ratio curves to TensorBoard."""
    if not stats.ratios:
        return

    values = torch.as_tensor(list(stats.ratios.values()), dtype=torch.float32)
    writer.add_scalar("adapter_update_ratio/mean", float(values.mean().item()), global_step)
    writer.add_scalar("adapter_update_ratio/max", float(values.max().item()), global_step)
    writer.add_scalar("adapter_update_ratio/min", float(values.min().item()), global_step)
    writer.add_scalar("adapter_update_ratio/median", float(values.median().item()), global_step)

    for name, ratio in stats.ratios.items():
        writer.add_scalar(f"adapter_update_ratio/{name}", ratio, global_step)

    total_ratio = stats.update_norm_total / max(stats.weight_norm_total, eps)
    writer.add_scalar("adapter_norm/update_total", stats.update_norm_total, global_step)
    writer.add_scalar("adapter_norm/weight_total", stats.weight_norm_total, global_step)
    writer.add_scalar("adapter_norm/grad_total", stats.grad_norm_total, global_step)
    writer.add_scalar("adapter_update_ratio/total", total_ratio, global_step)
