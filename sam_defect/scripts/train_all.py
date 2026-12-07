#!/usr/bin/env python3
"""Train decoder adapters on top of a frozen fine-tuned SAM1 image encoder."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "sam1_origin") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "sam1_origin"))

from sam_defect.decoder_ft.models.sam1_decoder_ft import Sam1DecoderFineTuner
from sam_defect.decoder_ft.modules.checkpoint import (
    load_adapter_checkpoint,
    load_training_checkpoint,
    save_adapter_checkpoint,
    save_training_checkpoint,
)
from sam_defect.decoder_ft.modules.datasets import SamInstanceDataset, collate_samples
from sam_defect.decoder_ft.modules.engine import run_epoch
from sam_defect.decoder_ft.modules.losses import (
    BCEWithDiceContourLoss,
    BCEWithDiceLoss,
    InstanceBCEDiceBoundaryLoss,
    load_subgroup_loss_weights,
)
from sam_defect.decoder_ft.modules.tensorboard import create_tensorboard_writer, log_epoch_metrics
from sam_defect.decoder_ft.modules.utils import resolve_device, resolve_split_path, set_seed
from sam_defect.encoder_ft.modules.checkpoint import load_encoder_ft_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune decoder adapters with a frozen fine-tuned encoder.")
    parser.add_argument("--sam_checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--encoder_checkpoint", type=Path, required=True)
    parser.add_argument(
        "--adapter_checkpoint",
        "--init_adapter_checkpoint",
        dest="adapter_checkpoint",
        type=Path,
        default=None,
        help="Optional decoder adapter checkpoint used as initialization.",
    )
    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--train_dir", type=Path, default=Path("data/archive/splits/train.txt"))
    parser.add_argument("--val_dir", type=Path, default=Path("data/archive/splits/val.txt"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--prompt_type", choices=("point", "box"), required=True)
    parser.add_argument("--adapter_position", choices=("mlp", "block_end"), default=None)
    parser.add_argument("--adapter_layers", default=None)
    parser.add_argument("--adapter_bottleneck_dim", type=int, default=None)
    parser.add_argument("--train_target", choices=("adapter", "output_head"), default=None)
    parser.add_argument(
        "--loss_type",
        choices=("bce_dice", "bce_dice_contour", "instance_bce_dice_boundary"),
        default="instance_bce_dice_boundary",
    )
    parser.add_argument("--contour_loss_weight", type=float, default=0.2)
    parser.add_argument("--boundary_loss_weight", type=float, default=0.0)
    parser.add_argument("--bce_pos_weight", type=float, default=1.0)
    parser.add_argument("--bce_reduction", choices=("full", "roi_balanced"), default="full")
    parser.add_argument("--roi_bce_padding", type=int, default=16)
    parser.add_argument("--cldice_weight", type=float, default=0.0)
    parser.add_argument("--cldice_iterations", type=int, default=10)
    parser.add_argument("--loss_space", type=int, choices=(256, 1024), default=1024)
    parser.add_argument("--use_subgroup_loss_weight", action="store_true")
    parser.add_argument(
        "--subgroup_metrics_csv",
        type=Path,
        default=Path("outputs/analysis/9/eval_origin_sam1_box/subgroup_metrics.csv"),
    )
    parser.add_argument("--subgroup_loss_alpha", type=float, default=0.5)
    parser.add_argument("--subgroup_loss_min_weight", type=float, default=0.75)
    parser.add_argument("--subgroup_loss_max_weight", type=float, default=2.0)
    parser.add_argument("--use_weighted_sampler", action="store_true")
    parser.add_argument("--box_jitter", action="store_true")
    parser.add_argument("--use_augmentation", action="store_true")
    parser.add_argument("--warmup_aug_epochs", type=int, default=5)
    parser.add_argument("--small_crop_prob", type=float, default=0.6)
    parser.add_argument("--sample_weight_alpha", type=float, default=0.5)
    parser.add_argument("--max_sample_weight", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch_size", type=int, default=11)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--lr_schedule", choices=("none", "step"), default="none")
    parser.add_argument("--lr_decay_epoch", type=int, default=10)
    parser.add_argument("--lr_after_decay", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu_id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_dir", type=Path, default=None)
    parser.add_argument("--monitor_interval", type=int, default=50)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    return parser.parse_args()


def load_decoder_metadata(path: Path | None, device: str) -> dict:
    if path is None:
        return {}
    checkpoint = torch.load(path, map_location=device)
    return checkpoint if isinstance(checkpoint, dict) else {}


def resolve_adapter_config(args: argparse.Namespace, metadata: dict) -> tuple[str, str | None, int, str]:
    train_target = args.train_target or str(metadata.get("train_target", "adapter"))
    adapter_position = args.adapter_position or str(metadata.get("adapter_position", "mlp"))
    adapter_layers = args.adapter_layers if args.adapter_layers is not None else metadata.get("adapter_layers")
    adapter_dim = args.adapter_bottleneck_dim
    if adapter_dim is None:
        adapter_dim = int(metadata.get("adapter_bottleneck_dim", 64))
    return adapter_position, adapter_layers, adapter_dim, train_target


def build_loader(
    dataset: SamInstanceDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False if sampler is not None else shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_samples,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def build_weighted_sampler(dataset: SamInstanceDataset, seed: int) -> WeightedRandomSampler:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(dataset.sample_weights(), dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


def build_criterion(args: argparse.Namespace) -> torch.nn.Module:
    if args.loss_type == "bce_dice":
        return BCEWithDiceLoss()
    if args.loss_type == "bce_dice_contour":
        return BCEWithDiceContourLoss(contour_weight=args.contour_loss_weight)
    if args.loss_type == "instance_bce_dice_boundary":
        subgroup_weights = None
        if args.use_subgroup_loss_weight:
            subgroup_weights = load_subgroup_loss_weights(
                args.subgroup_metrics_csv,
                args.prompt_type,
                alpha=args.subgroup_loss_alpha,
                min_weight=args.subgroup_loss_min_weight,
                max_weight=args.subgroup_loss_max_weight,
            )
        return InstanceBCEDiceBoundaryLoss(
            pos_weight=args.bce_pos_weight,
            boundary_weight=args.boundary_loss_weight,
            subgroup_weights=subgroup_weights,
            bce_reduction=args.bce_reduction,
            roi_padding=args.roi_bce_padding,
            cldice_weight=args.cldice_weight,
            cldice_iterations=args.cldice_iterations,
        )
    raise ValueError(f"Unsupported loss type: {args.loss_type}")


def set_epoch_learning_rate(optimizer: torch.optim.Optimizer, args: argparse.Namespace, epoch: int) -> float:
    lr = args.lr_after_decay if args.lr_schedule == "step" and epoch > args.lr_decay_epoch else args.learning_rate
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device, args.gpu_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_decoder_metadata(args.adapter_checkpoint, device)
    adapter_position, adapter_layers, adapter_dim, train_target = resolve_adapter_config(args, metadata)

    model = Sam1DecoderFineTuner(
        args.sam_checkpoint,
        args.model_type,
        device=device,
        adapter_position=adapter_position,
        adapter_bottleneck_dim=adapter_dim,
        adapter_layers=adapter_layers,
        train_target=train_target,
    )
    load_encoder_ft_checkpoint(args.encoder_checkpoint, model.sam, device)
    if args.adapter_checkpoint is not None:
        load_adapter_checkpoint(args.adapter_checkpoint, model.sam.mask_decoder, device)
    model.freeze_for_fine_tuning()

    total, trainable, ratio = model.parameter_summary()
    print(f"Training device: {device}")
    print(f"Loaded frozen encoder: {args.encoder_checkpoint}")
    if args.adapter_checkpoint is not None:
        print(f"Loaded adapter init: {args.adapter_checkpoint}")
    else:
        print("Adapter init: new zero-output adapter on the original SAM decoder")
    print(f"Adapter config: target={train_target}, position={adapter_position}, layers={adapter_layers}, dim={adapter_dim}")
    print(f"Total parameters: {total}")
    print(f"Trainable parameters: {trainable}")
    print(f"Trainable ratio: {ratio:.6f}")

    image_size = model.sam.image_encoder.img_size
    print("Building train dataset...")
    train_dataset = SamInstanceDataset(
        args.data_dir,
        resolve_split_path(args.train_dir, "train"),
        args.prompt_type,
        image_size,
        args.seed,
        enable_augmentation=args.use_augmentation,
        warmup_aug_epochs=args.warmup_aug_epochs,
        small_crop_prob=args.small_crop_prob,
        sample_weight_alpha=args.sample_weight_alpha,
        max_sample_weight=args.max_sample_weight,
        box_jitter=args.box_jitter,
    )
    print(f"Train samples: {len(train_dataset)}")

    print("Building val dataset...")
    val_dataset = SamInstanceDataset(
        args.data_dir,
        resolve_split_path(args.val_dir, "val"),
        args.prompt_type,
        image_size,
        args.seed + 1,
        enable_augmentation=False,
        sample_weight_alpha=args.sample_weight_alpha,
        max_sample_weight=args.max_sample_weight,
        box_jitter=False,
    )
    print(f"Val samples: {len(val_dataset)}")

    pin_memory = device.startswith("cuda")
    train_sampler = build_weighted_sampler(train_dataset, args.seed) if args.use_weighted_sampler else None
    train_loader = build_loader(train_dataset, args.batch_size, True, args.num_workers, pin_memory, train_sampler)
    val_loader = build_loader(val_dataset, args.batch_size, False, args.num_workers, pin_memory)

    criterion = build_criterion(args)
    optimizer = torch.optim.AdamW(
        model.fine_tune_parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    use_amp = bool(args.amp and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    if args.amp and not use_amp:
        warnings.warn("AMP was requested but CUDA is unavailable; running without AMP.", stacklevel=2)

    best_path = args.output_dir / "best_adapter.pt"
    last_path = args.output_dir / "last_checkpoint.pt"
    writer = create_tensorboard_writer(args.output_dir, args.log_dir)
    start_epoch = 1
    best_iou = -1.0
    best_val_loss = float("inf")
    early_stop_wait = 0

    resume_path = args.resume
    if resume_path is None and args.auto_resume and last_path.exists():
        resume_path = last_path
    elif resume_path is None and args.auto_resume:
        print(f"Auto resume requested, but checkpoint not found: {last_path}")

    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        start_epoch, best_iou = load_training_checkpoint(
            resume_path,
            model.sam.mask_decoder,
            optimizer,
            scaler,
            device,
        )
        print(f"Resumed from {resume_path}")
        print(f"Start epoch: {start_epoch}")
        print(f"Best IoU so far: {best_iou:.4f}")

    print("Start training...")
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            current_lr = set_epoch_learning_rate(optimizer, args, epoch)
            train_metrics = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                args.prompt_type,
                epoch,
                scaler=scaler,
                use_amp=use_amp,
                writer=writer,
                monitor_interval=args.monitor_interval,
                track_class_counts=args.use_weighted_sampler,
                loss_space=args.loss_space,
            )
            sampled_class_counts = train_metrics.pop("class_counts", None)
            with torch.no_grad():
                val_metrics = run_epoch(
                    model,
                    val_loader,
                    criterion,
                    None,
                    args.prompt_type,
                    epoch,
                    scaler=None,
                    use_amp=use_amp,
                    loss_space=args.loss_space,
                )

            if val_metrics["iou"] > best_iou:
                best_iou = val_metrics["iou"]
                save_adapter_checkpoint(
                    best_path,
                    model.sam.mask_decoder,
                    epoch=epoch,
                    val_iou=best_iou,
                    prompt_type=args.prompt_type,
                    adapter_position=adapter_position,
                    adapter_bottleneck_dim=adapter_dim,
                    adapter_layers=adapter_layers,
                    train_target=train_target,
                )

            save_training_checkpoint(
                last_path,
                model.sam.mask_decoder,
                optimizer,
                scaler,
                epoch=epoch,
                best_iou=best_iou,
                prompt_type=args.prompt_type,
                adapter_position=adapter_position,
                adapter_bottleneck_dim=adapter_dim,
                adapter_layers=adapter_layers,
                train_target=train_target,
            )
            log_epoch_metrics(writer, train_metrics, val_metrics, optimizer, best_iou, epoch)

            val_loss = float(val_metrics["loss"])
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_wait = 0
            else:
                early_stop_wait += 1

            if sampled_class_counts is not None:
                print(f"Epoch {epoch}: {sampled_class_counts}")

            print(
                f"Epoch {epoch:03d} | "
                f"lr={current_lr:.2e} | "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"val_iou={val_metrics['iou']:.4f} | "
                f"val_dice={val_metrics['dice']:.4f}"
            )
            print(f"Last checkpoint saved to: {last_path}")
            if args.early_stop_patience > 0 and early_stop_wait >= args.early_stop_patience:
                print(
                    f"Early stopping triggered: val_loss did not improve for "
                    f"{args.early_stop_patience} consecutive epochs."
                )
                break
    finally:
        writer.close()


if __name__ == "__main__":
    main()
