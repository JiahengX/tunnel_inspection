"""Training and validation loops for SAM decoder fine-tuning."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from sam_defect.fine_tuning.models.sam1_decoder_ft import Sam1DecoderFineTuner
from sam_defect.fine_tuning.modules.losses import BCEWithDiceLoss
from sam_defect.fine_tuning.modules.metrics import binary_metrics_from_logits


def run_epoch(
    model: Sam1DecoderFineTuner,
    loader: DataLoader,
    criterion: BCEWithDiceLoss,
    optimizer: torch.optim.Optimizer | None,
    prompt_type: str,
    epoch: int,
    scaler: torch.cuda.amp.GradScaler | None = None,
    use_amp: bool = False,
) -> dict[str, float]:
    """Run one train or validation epoch."""
    is_train = optimizer is not None
    model.sam.mask_decoder.train(mode=is_train)
    model.sam.image_encoder.eval()
    model.sam.prompt_encoder.eval()
    metric_totals = {"loss": 0.0, "iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}
    count = 0

    mode = "train" if is_train else "val"
    progress = tqdm(loader, desc=f"Epoch {epoch:03d} [{mode}]", dynamic_ncols=True)
    for batch in progress:
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        batch_loss = None
        batch_metrics = {key: 0.0 for key in metric_totals}
        for sample in batch:
            kwargs = {}
            if prompt_type == "point":
                kwargs["point_coords"] = sample["point_coords"]
                kwargs["point_labels"] = sample["point_labels"]
            else:
                kwargs["box"] = sample["box"]

            with torch.cuda.amp.autocast(enabled=use_amp):
                mask_logits, _ = model.forward_single(
                    transformed_image=sample["image"],
                    original_size=sample["original_size"],
                    multimask_output=False,
                    **kwargs,
                )
                target = sample["target"].to(model.device)
                loss = criterion(mask_logits, target)

            batch_loss = loss if batch_loss is None else batch_loss + loss
            metrics = binary_metrics_from_logits(mask_logits, target)

            batch_metrics["loss"] += float(loss.detach().item())
            for key, value in metrics.items():
                batch_metrics[key] += value

        batch_size = len(batch)
        if batch_loss is not None and is_train:
            mean_batch_loss = batch_loss / batch_size
            if scaler is not None and use_amp:
                scaler.scale(mean_batch_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                mean_batch_loss.backward()
                optimizer.step()

        for key in metric_totals:
            metric_totals[key] += batch_metrics[key]
        count += batch_size

        progress.set_postfix(
            loss=f"{metric_totals['loss'] / max(count, 1):.4f}",
            iou=f"{metric_totals['iou'] / max(count, 1):.4f}",
            dice=f"{metric_totals['dice'] / max(count, 1):.4f}",
        )

    return {key: value / max(count, 1) for key, value in metric_totals.items()}
