"""Training and validation loops for SAM decoder fine-tuning."""

from __future__ import annotations

from collections import Counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from sam_defect.decoder_ft.models.sam1_decoder_ft import Sam1DecoderFineTuner
from sam_defect.decoder_ft.modules.metrics import binary_metrics_from_logits
from sam_defect.decoder_ft.modules.monitoring import (
    compute_actual_update_stats,
    log_adapter_update_stats,
    snapshot_adapter_params,
)


def run_epoch(
    model: Sam1DecoderFineTuner,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    prompt_type: str,
    epoch: int,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    writer: SummaryWriter | None = None,
    monitor_interval: int = 1,
    track_class_counts: bool = False,
    loss_space: int = 256,
) -> dict[str, object]:
    """Run one train or validation epoch."""
    is_train = optimizer is not None
    model.sam.mask_decoder.train(mode=is_train)
    model.sam.image_encoder.eval()
    model.sam.prompt_encoder.eval()
    metric_totals = {"loss": 0.0, "iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}
    class_counts: Counter[str] = Counter()
    count = 0

    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)

    mode = "train" if is_train else "val"
    progress = tqdm(loader, desc=f"Epoch {epoch:03d} [{mode}]", dynamic_ncols=True)
    for batch_idx, batch in enumerate(progress):
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            mask_logits, _ = model.forward_batch(
                batch,
                prompt_type=prompt_type,
                multimask_output=False,
            )
            full_targets = torch.cat(
                [
                    sample["target"].to(model.device)
                    for sample in batch
                ],
                dim=0,
            )
            if loss_space == 1024:
                logits_for_loss = F.interpolate(
                    mask_logits,
                    size=full_targets.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                targets = full_targets
            elif loss_space == 256:
                logits_for_loss = mask_logits
                targets = F.interpolate(
                    full_targets,
                    size=mask_logits.shape[-2:],
                    mode="nearest",
                )
            else:
                raise ValueError(f"Unsupported loss_space: {loss_space}")

            if getattr(criterion, "accepts_batch", False):
                loss = criterion(logits_for_loss, targets, batch=batch)
            else:
                loss = criterion(logits_for_loss, targets)

        metrics = binary_metrics_from_logits(logits_for_loss, targets)

        batch_size = len(batch)
        if is_train and track_class_counts:
            class_counts.update(str(sample["class_name"]) for sample in batch)

        if is_train:
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                before_step = snapshot_adapter_params(model)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                before_step = snapshot_adapter_params(model)
                optimizer.step()

            if writer is not None and monitor_interval > 0 and batch_idx % monitor_interval == 0:
                global_step = (epoch - 1) * len(loader) + batch_idx
                stats = compute_actual_update_stats(before_step, model)
                log_adapter_update_stats(writer, stats, global_step)

        metric_totals["loss"] += float(loss.detach().item()) * batch_size
        for key, value in metrics.items():
            metric_totals[key] += value * batch_size
        count += batch_size

        progress.set_postfix(
            loss=f"{metric_totals['loss'] / max(count, 1):.4f}",
            iou=f"{metric_totals['iou'] / max(count, 1):.4f}",
            dice=f"{metric_totals['dice'] / max(count, 1):.4f}",
        )

    metrics_out: dict[str, object] = {
        key: value / max(count, 1) for key, value in metric_totals.items()
    }
    if is_train and track_class_counts:
        metrics_out["class_counts"] = dict(class_counts)
    return metrics_out
